"""Synthetic generation batches exercise the real CLI acceptance/retry loop."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from rdkit import Chem

from flowr.gen import generate_from_pdb as cli


@pytest.fixture
def run_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_from_pdb",
            "--pdb_file",
            "synthetic.pdb",
            "--ligand_file",
            "synthetic.sdf",
            "--pocket_type",
            "holo",
            "--arch",
            "pocket",
        ],
    )
    args = cli.get_args()
    args.save_dir = str(tmp_path)
    args.gpus = 0
    args.sample_n_molecules_per_target = 1
    args.max_sample_iter = 1
    args.substructure_inpainting = True
    args.substructure = [0]  # Replace the first carbon of CCO, preserving C-O.
    args.filter_valid_unique = True
    args.filter_cond_substructure = True
    args.filter_diversity = True
    args.optimize_gen_ligs = False
    args.optimize_gen_ligs_hs = False
    args.calculate_strain_energies = False
    args.calculate_pb_valid = False

    reference = Chem.MolFromSmiles("CCO")
    model = Mock(coord_scale=1)
    model.to.return_value = model
    model._generate_ligs.return_value = [reference]
    model.retrieve_ligs_with_hs.return_value = reference
    model.retrieve_pdbs.return_value = "synthetic.pdb"
    model.retrieve_pdbs_with_hs.return_value = "synthetic.pdb"
    hparams = {"remove_hs": False, "remove_aromaticity": False}
    monkeypatch.setattr(cli, "load_model", lambda args: (model, hparams, *([None] * 6)))
    monkeypatch.setattr(cli.util, "load_util", lambda *a: (None, SimpleNamespace()))
    monkeypatch.setattr(cli.util, "get_guidance_params", lambda args: None)
    monkeypatch.setattr(cli.util, "load_data_from_pdb", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "get_dataset", lambda *a: None)
    data = {"lig_mask": torch.ones(1, 3)}
    monkeypatch.setattr(cli.util, "get_dataloader", lambda *a, **kw: [(None, data, None, None)])
    monkeypatch.setattr(cli.util, "repair_stats_summary", lambda model: {})
    monkeypatch.setattr(cli.util, "print_repair_stats", lambda stats: None)
    saved = Mock()
    monkeypatch.setattr(cli.torch, "save", saved)
    monkeypatch.setattr(cli, "write_sdf_file", Mock())

    def run(batches):
        generate = Mock(side_effect=batches)
        monkeypatch.setattr(cli, "generate_ligands_per_target", generate)
        cli.evaluate(args)
        return saved.call_args.args[0], generate.call_count

    return run


@pytest.mark.parametrize(
    "first_batch",
    [[], [None], [Chem.MolFromSmiles("CCC")]],
    ids=["empty-generation", "no-valid-molecules", "no-preserving-molecules"],
)
def test_empty_batch_retries_and_accepts_a_later_preserving_molecule(run_cli, first_batch):
    preserving = Chem.MolFromSmiles("CCO")
    output, attempts = run_cli([first_batch, [preserving]])
    assert attempts == 2
    assert output["gen_ligs"] == [preserving]
    assert output["n_delivered"] == 1


def test_empty_batches_exhaust_the_bound_with_a_clear_failure(run_cli):
    with pytest.raises(RuntimeError, match="could not find any ligands"):
        run_cli([[None], [None]])
