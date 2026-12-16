"""The opt-in final constraint pass acts on the prediction sent to molecule decoding.

Real CPU tensors, sampler control flow and MolBuilder inpainting; deterministic
prediction/integration doubles avoid checkpoints and pretrained inference.
"""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.nn.functional import one_hot

from flowr.gen.generate import generate_ligands_per_target
from flowr.gen.generate_from_pdb import get_args
from flowr.models.fm_pocket import LigandPocketCFM
from flowr.models.mol_builder import MolBuilder


def clone_tensors(data):
    return {key: value.clone() if torch.is_tensor(value) else value for key, value in data.items()}


def distributions(indices, classes):
    return one_hot(torch.tensor([indices]), num_classes=classes).float()


class DeterministicPredictor:
    """Run the production sampler with controlled predictions at its model boundary."""

    _generate = LigandPocketCFM._generate
    _update_times = LigandPocketCFM._update_times
    sc_charges = False
    _inpaint_self_condition = False
    self_condition = False
    sc_recycle_steps = 1
    inpainting_mode = True
    inpainting_mode_inf = "fragment"
    graph_inpainting = False
    flow_interactions = False
    coord_scale = 2.0

    def __init__(self, step_prediction, final_prediction):
        self.predictions = iter([step_prediction, final_prediction])
        self.builder = MolBuilder(vocab=None, vocab_charges=None, n_workers=1)
        self.gen = SimpleNamespace(get_pocket_encoding=lambda *a, **kw: (None, None))
        self.integrator = SimpleNamespace(
            use_sde_simulation=False,
            step=lambda curr, predicted, *a: clone_tensors(predicted),
        )

    def __call__(self, *args, **kwargs):
        return clone_tensors(next(self.predictions))

    def _get_predictions(self, output):
        return output, {}


@pytest.fixture
def sample():
    prior = {
        "coords": torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]),
        "atomics": distributions([7, 6, 6], 10),
        "bonds": distributions([[0, 1, 0], [1, 0, 1], [0, 1, 0]], 3),
        "mask": torch.ones(1, 3, dtype=torch.bool),
        "fragment_mask": torch.tensor([[True, True, False]]),
        "fragment_mode": "fragment",
    }
    final_prediction = {
        "coords": prior["coords"] + 5,
        "atomics": distributions([6, 6, 9], 10),
        "bonds": distributions([[0, 2, 0], [2, 0, 2], [0, 2, 0]], 3),
        "mask": prior["mask"].clone(),
    }
    step_prediction = clone_tensors(final_prediction)
    step_prediction["coords"] = prior["coords"] + 3
    step_prediction["atomics"] = distributions([6, 6, 8], 10)
    step_prediction["bonds"] = prior["bonds"].clone()
    model = DeterministicPredictor(step_prediction, final_prediction)
    com = torch.tensor([10.0, 20.0, 30.0])
    pocket = {
        "coords": torch.zeros(1, 1, 3),
        "atom_names": torch.ones(1, 1, dtype=torch.long),
        "charges": torch.ones(1, 1, 1),
        "bonds": torch.ones(1, 1, 1, 1),
        "res_names": torch.ones(1, 1, dtype=torch.long),
        "mask": torch.ones(1, 1, dtype=torch.bool),
        "complex": [SimpleNamespace(com=com, metadata={"system_id": "synthetic"})],
    }

    def run(**options):
        return model._generate(prior, pocket, steps=1, times=[torch.zeros(1)] * 3, **options)

    return SimpleNamespace(
        run=run,
        model=model,
        prior=prior,
        pocket=pocket,
        final_prediction=final_prediction,
        com=com,
    )


@pytest.mark.parametrize("feature", ["atomics", "bonds", "coords"])
def test_final_inpaint_restores_kept_features_before_coordinate_restoration(sample, feature):
    output = sample.run(final_inpaint=True)
    expected = sample.prior[feature]
    if feature == "coords":
        expected = expected * sample.model.coord_scale + sample.com
    if feature == "bonds":
        torch.testing.assert_close(
            output[feature][:, :2, :2].argmax(-1), expected[:, :2, :2].argmax(-1)
        )
    else:
        torch.testing.assert_close(output[feature][:, :2], expected[:, :2])


def test_final_inpaint_retains_the_final_prediction_for_the_editable_region(sample):
    output = sample.run(final_inpaint=True)
    final = sample.final_prediction
    torch.testing.assert_close(output["atomics"][:, 2], final["atomics"][:, 2])
    torch.testing.assert_close(
        output["bonds"][:, 1, 2].argmax(-1), final["bonds"][:, 1, 2].argmax(-1)
    )
    torch.testing.assert_close(
        output["coords"][:, 2],
        final["coords"][:, 2] * sample.model.coord_scale + sample.com,
    )


def test_default_sampling_returns_the_unconstrained_final_prediction(sample):
    output = sample.run()  # Do not pass final_inpaint: pin the existing default.
    for feature in ("atomics", "bonds", "coords"):
        expected = sample.final_prediction[feature]
        if feature == "coords":
            expected = expected * sample.model.coord_scale + sample.com
        torch.testing.assert_close(output[feature], expected)


@pytest.fixture
def cli_prediction(sample, monkeypatch, enabled):
    argv = [
        "generate_from_pdb",
        "--pdb_file",
        "synthetic.pdb",
        "--ligand_file",
        "synthetic.sdf",
        "--pocket_type",
        "holo",
        "--arch",
        "pocket",
        "--substructure_inpainting",
        "--substructure",
        "2",
        "--integration_steps",
        "1",
    ]
    if enabled:
        argv += ["--final_inpaint", "--filter_cond_substructure", "--filter_valid_unique"]
    monkeypatch.setattr(sys, "argv", argv)
    args = get_args()
    model = sample.model
    monkeypatch.setattr(
        model.builder, "extract_ligand_from_complex", lambda data: clone_tensors(sample.prior)
    )
    monkeypatch.setattr(
        model.builder, "extract_pocket_from_complex", lambda data: clone_tensors(sample.pocket)
    )
    model._generate_mols = Mock(return_value=[])
    prior = {**sample.prior, "interactions": None}
    posterior = {**sample.pocket, "interactions": None}

    generate_ligands_per_target(args, model, prior, posterior, device="cpu")

    return args, model._generate_mols.call_args.args[0]


@pytest.mark.parametrize("enabled", [False, True])
def test_pdb_cli_forwards_final_inpaint_to_the_prediction_used_for_decoding(
    sample,
    cli_prediction,
    enabled,
):
    args, decoded = cli_prediction
    assert args.final_inpaint is enabled
    assert args.filter_cond_substructure is enabled
    expected = sample.prior if enabled else sample.final_prediction
    torch.testing.assert_close(decoded["atomics"][:, :2], expected["atomics"][:, :2])
    torch.testing.assert_close(
        decoded["bonds"][:, :2, :2].argmax(-1), expected["bonds"][:, :2, :2].argmax(-1)
    )
