# Enamine screens with Boltz, NESSO or FlashBind

## Setup

```bash
uv venv --python 3.11
bash external/setup_bap.sh
```

The script checks out the pinned BAP revision in `external/binding_affinity_pipeline`, installs MolBO and BAP in `.venv`, and creates separate environments for Boltz, NESSO, FlashBind, and FABind+. It caches the FlashBind and FABind+ checkpoints and the ESM3 and ESM2 weights. Use the same Hugging Face and PyTorch caches when running screens.

If the ESM3 weights are missing from your cache, get access to [ESM3 on Hugging Face](https://huggingface.co/EvolutionaryScale/esm3-sm-open-v1) and set `HF_TOKEN` or run `hf auth login` before setup.

## Prepare Enamine

Upload the Enamine CSV with `compound_id` and `smiles` columns to `data/enamine/morgan-r2-count-2048/compounds.csv`. From the repository root, run the following to generate fingerprints:

```bash
source .venv/bin/activate
python -m scripts.prepare_enamine
```

The script writes `features.npy` next to the CSV using Morgan count fingerprints (radius 2, 2048 columns).

## Targets

Each target has its own directory under `data/targets/` containing two files.

- `prepared.pdb` contains the prepared receptor structure. FABind+ predicts ligand poses against this structure and FlashBind crops it around each pose as needed.
- `sequence.fasta` contains the receptor sequences, one record per chain.

The example target is in `data/targets/CDK10/`. Boltz runs without pocket conditioning and retrieves missing alignments from ColabFold over the network. Alternatively, you can place corresponding alignments in the target's `msa_cache/boltz-2/` directory beforehand.

## Run a screen

```bash
sbatch examples/run_enamine.sh target=cdk10 oracle=nesso
sbatch examples/run_enamine.sh target=cdk10 oracle=boltz
sbatch examples/run_enamine.sh target=cdk10 oracle=flashbind
```

To inspect the resolved settings without submitting a job, use Hydra's `--cfg job --resolve` flags.

```bash
bash examples/run_enamine.sh target=cdk10 oracle=boltz --cfg job --resolve
```

The default Enamine screening configuration in `configs/enamine_screen.yaml` uses seed 42, 32 successful initial evaluations, and 10,000 total attempts. Failed scores consume the budget and stay out of GP training. A float64 Tanimoto GP ranks candidates with pointwise UCB (beta 1) in chunks of 256 and selects 32 per round. BAP scores four ligands per batch using mean aggregation.

To normalize scores by molecular size, set `oracle.sile_power` when launching the screen.

```bash
sbatch examples/run_enamine.sh target=cdk10 oracle=nesso oracle.sile_power=0.3
```

## Add a new target

For example, to screen CDK9, place your prepared files in `data/targets/CDK9/`.

```text
data/targets/CDK9/
├── prepared.pdb
└── sequence.fasta
```

Create `configs/target/cdk9.yaml` using the existing `cdk10.yaml` as a template. Set `name` to match the target directory exactly, including capitalization.

```yaml
name: CDK9
target_dir: data/targets/${target.name}
```

Use the YAML filename (`cdk9.yaml`) without its extension to select the target.

```bash
sbatch examples/run_enamine.sh target=cdk9 oracle=nesso
```

## Resume and outputs

The default output is `runs/enamine/<oracle>_<target>/seed<seed>/`. Each SILE power automatically gets a separate directory. The CDK10 example with `oracle.sile_power=0.3` writes to `runs/enamine/nesso_CDK10_sile0.3/seed42/`.

Rerun the same command to continue from `history.pt`. Checkpoints store row IDs and scores. Keep the pool, target, and scoring settings unchanged when resuming. Use `output=...` for independent runs that would otherwise share a directory. Set `resume=false` to reject an existing run.

The runner saves `config.yaml`, `history.pt`, `evaluations.csv`, `metrics.csv`,
and `summary.json`. BAP caches scores under `scores/` in the run directory.
