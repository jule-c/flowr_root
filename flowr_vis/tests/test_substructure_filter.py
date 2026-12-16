"""Preservation failures must not bypass filtering in either UI workflow.

All molecules are synthetic. No checkpoint, input files or inference are required.
Run with the cpu, dev and vis extras installed.
"""

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

pytest.importorskip("fastapi", reason="worker tests require the vis extra")


@pytest.fixture
def worker(monkeypatch, tmp_path):
    # The standalone worker imports its sibling chem_utils module.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module("flowr_vis.worker")
    monkeypatch.setattr(module, "WORK_DIR", tmp_path)
    monkeypatch.setattr(module, "DEVICE", "cpu")
    return module


@pytest.fixture
def molecules():
    mols = [Chem.MolFromSmiles(smiles) for smiles in ("CCO", "CCC", "NCO")]
    for mol in mols:
        AllChem.Compute2DCoords(mol)
    return mols


def filter_batch(worker, candidates, refs, original):
    return worker._filter_substructure_batch(
        candidates,
        refs,
        original,
        inpainting_mode="substructure_inpainting",
        substructure_query=[0],
    )


def test_failed_decode_does_not_prevent_checking_other_candidates(worker, molecules):
    reference, rejected, accepted = molecules
    assert filter_batch(worker, [None, rejected, accepted], [reference] * 3, reference) == [
        accepted
    ]


def test_removing_failed_decodes_keeps_reference_pairs_aligned(worker, molecules):
    reference, rejected, accepted = molecules
    assert filter_batch(worker, [None, accepted], [rejected, reference], None) == [accepted]


def test_original_reference_is_used_when_tensor_reference_check_fails(worker, molecules):
    reference, rejected, accepted = molecules
    assert filter_batch(worker, [rejected, accepted], [None, None], reference) == [accepted]


def test_successful_empty_match_does_not_fall_back_to_a_different_reference(worker, molecules):
    reference, rejected, _ = molecules
    assert filter_batch(worker, [rejected], [reference], rejected) == []


@pytest.fixture
def run_worker(worker, molecules, monkeypatch):
    def run(workflow, failure):
        reference, rejected, _ = molecules
        model = Mock(coord_scale=1)
        model._generate_ligs.return_value = (
            None if failure == "missing-reference" else [reference, reference]
        )
        state = dict(
            model=model,
            hparams={"remove_hs": False, "remove_aromaticity": False},
            vocab=None,
            vocab_charges=None,
        )
        monkeypatch.setattr(worker, "_model_state", state)
        monkeypatch.setattr(worker, "_mol_model_state", state)
        monkeypatch.setattr(
            worker,
            "_read_ligand_mol",
            lambda path: None if failure == "missing-reference" else reference,
        )
        monkeypatch.setattr(worker, "load_util", lambda *a: (None, SimpleNamespace()))
        monkeypatch.setattr(worker, "load_util_mol", lambda *a: (None, SimpleNamespace()))
        monkeypatch.setattr(worker, "load_data_from_pdb", lambda *a, **kw: None)
        monkeypatch.setattr(worker, "load_data_from_sdf_mol", lambda *a, **kw: [None])
        dataset = Mock()
        dataset.sample_n_molecules_per_target.return_value = dataset
        monkeypatch.setattr(worker, "PocketComplexBatch", Mock())
        monkeypatch.setattr(worker, "GeometricDataset", Mock(return_value=dataset))
        monkeypatch.setattr(worker, "GeometricMolBatch", Mock(return_value=dataset))
        data = {"lig_mask": torch.ones(1, 3)}
        monkeypatch.setattr(
            worker.gen_util, "get_dataloader", lambda *a, **kw: [(None, data, None, None)]
        )
        generate = Mock(
            side_effect=lambda *a, **kw: (
                [None, rejected] if failure == "failed-decode" else [rejected]
            )
        )
        monkeypatch.setattr(worker, "generate_ligands_per_target", generate)
        monkeypatch.setattr(worker, "generate_molecules", generate)
        if failure == "exception":
            monkeypatch.setattr(
                worker.gen_util,
                "filter_substructure",
                Mock(side_effect=ValueError("synthetic filter failure")),
            )
        health = Mock()
        monkeypatch.setattr(worker, "_run_health_checks", health)
        for name in ("_default_args", "_default_args_mol"):
            original = getattr(worker, name)

            def defaults(_original=original, **overrides):
                return _original(**overrides, max_sample_iter=1)

            monkeypatch.setattr(worker, name, defaults)

        config = dict(
            n_samples=1,
            batch_size=1,
            integration_steps=1,
            gen_mode="substructure_inpainting",
            fixed_atoms=[0],
            filter_valid_unique=False,
            filter_cond_substructure=True,
        )
        job = dict(job_id="synthetic", protein_path="synthetic.pdb", ligand_path="synthetic.sdf")
        if workflow == "sbdd":
            result = worker._run_flowr_generation(
                job, worker._GenerationConfig(**config, pocket_cutoff=6)
            )
        else:
            result = worker._run_flowr_generation_mol(job, worker._GenerationMolConfig(**config))

        return result, generate.call_count, health.call_args.kwargs

    return run


@pytest.mark.parametrize("workflow", ["sbdd", "lbdd"])
@pytest.mark.parametrize("failure", ["exception", "missing-reference", "failed-decode"])
def test_worker_does_not_count_unchecked_candidates_and_retries_within_bound(
    run_worker,
    workflow,
    failure,
):
    result, attempts, counts = run_worker(workflow, failure)
    assert result["results"] == []
    assert attempts == 2
    assert counts["sub_total_before"] == (4 if failure == "failed-decode" else 2)
    assert counts["sub_total_after"] == 0
