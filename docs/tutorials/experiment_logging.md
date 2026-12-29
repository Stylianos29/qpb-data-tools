# Experiment Logging with YAML

Quick guide for documenting your computational experiments.

## Why Log Experiments?

Future-you will forget why you chose specific parameters or what the
original goal was. These YAML files capture the scientific narrative
behind your data.

## File Location

Store YAML files as siblings to experiment directories:

```
data_files/raw/
├── invert/
│   ├── My_Experiment/          ← Data directory
│   ├── My_Experiment.yaml      ← Log file
│   └── ...
```

## Quick Start

Every time the pipeline (`run_complete_pipeline.sh`) parses a set in
`data_files/raw/`, it creates the set's YAML file if it is missing or
empty, and otherwise updates it. The `files`, `resources` and
`parameters` sections are read from the log files; you fill in
`purpose`, which is left as `TODO`, and, if there is anything to add,
the optional `notes`, which is left commented out. To run it by hand:

```bash
python core/src/utils/create_set_metadata_file.py \
   -i data_files/raw/invert/My_Experiment [--update] [--dry_run]
```

- `--update` rewrites only `files`, `resources` and `parameters` and
  keeps everything else as written. If one of them holds something the
  script would not write (a comment, or an entry of your own), the file
  is left unchanged and the diff shown; `--update --force` applies it.
- `--dry_run` prints the new file, or with `--update` the diff.
- Without `--update`, a YAML file with content is only overwritten with
  `--force`.
- Above 10 values (`--max_listed_values`), a varied value is given as
  its count and range (count only, for text).

Results and thoughts belong in the set's notebooks, not here.

### Resources: lines the job script must print

`resources` comes from these log lines. qpb prints the process grid and
threads; the rest must be printed by the job script, e.g.:

```bash
echo " Cluster: JURECA-DC"
echo " Partition: ${SLURM_JOB_PARTITION}"
echo " Number of nodes: ${SLURM_JOB_NUM_NODES}"
```

A value no log file records is written as `null`.

Or start from the template:

1. **Copy the template**:
   ```bash
   cp docs/experiment_logging/experiment_metadata_template.yaml \
      data_files/raw/invert/My_Experiment.yaml
   ```

2. **Fill in the sections** (~5 minutes):
   - `created` and `status`
   - `purpose`: Why are you doing this?
   - `notes` (optional): Anything the log files don't show: reasons for
     choices, problems, exclusions. Called `method` in older files.
   - `parameters`: What did you vary? What stayed fixed?

3. **Done!** You've documented your experiment.

## Minimal Example

```yaml
experiment:
  created: "2024-11-15"
  status: "completed"

purpose: |
  Estimate cost for Zolotarev method to compare with Diagonal KL.

notes: |
  Cost study only - used 1 spinor (not 12) to save resources.
  Single config (7200) with large condition number.
  Discarded .dat files - only needed timing from .txt files.

parameters:
  varied:
    ZolOrder: [1, 2, 3, 4, 5]
    m: [0.02, 1.0, 1.4, 1.8]
  
  fixed:
    config: 7200
    NSpinors: 1
```

## Key Principles

**DO**:
- Fill it out BEFORE or DURING the run (while it's fresh)
- Explain WHY you made choices, not just WHAT you did
- Use `[TODO]` for sections you'll fill later
- Keep it short - aim for 20-40 lines total

**DON'T**:
- Wait until paper-writing (you'll forget details)
- Just list parameters without rationale
- Over-format or make it perfect
- Skip it because "it's obvious" (it won't be in 6 months)

## Plot Title Settings

The pipeline's plots put every parameter that is constant across a plot
in its title, except a shared list of run and solver settings
(`DEFAULT_TITLE_EXCLUDED_PARAMETERS` in
`core/library/constants/visualization.py`) and each stage's own
additions. A set's YAML file can adjust this for that set alone:

```yaml
plotting:
  title:
    exclude:          # also leave these out
      - Lanczos_epsilon
      - Number_of_deflated_modes
    include:          # show these even if excluded by default
      - Solver_type
```

Names are column names, as in `TITLE_LABELS_BY_COLUMN_NAME`; unknown
ones are reported as warnings. The visualization scripts find
`data_files/raw/<program>/<set>.yaml` from the path of the processed
file they read, or take another file with `--set_metadata_file`.

## Gauge Configuration Settings

`APE_iterations` counts every APE smearing iteration: those applied by
the run itself (`APE iterations =` in the log file) plus those already
applied to the gauge configurations. The latter are read from the gauge
field path when it states them (`_apeN1a0p72` in the Nf0 paths). Some
paths only mark the configurations as smeared: the MILC ones end in
`-APE` without a count. For those, state it in the set's YAML file:

```yaml
gauge_configurations:
  initial_APE_iterations: 1
```

`create_set_metadata_file.py` adds this section, with `null  # TODO`,
when the log files need it. While it is `null` (or missing), the
processing stage leaves `APE_iterations` missing for those runs and
prints a warning. A count stated in the gauge field path takes
precedence over the YAML value; a conflict between them is reported.

## Automation

The template uses `{{ placeholders }}` for programmatic filling:

```python
import yaml

template = yaml.safe_load(open('template.yaml'))
template['experiment']['created'] = "2024-11-15"
template['parameters']['varied']['m'] = [0.02, 1.0, 1.4]

with open('My_Experiment.yaml', 'w') as f:
    yaml.dump(template, f)
```

## Reading Logs

Your analysis scripts can read these:

```python
import yaml
import os

def get_experiment_metadata(data_dir):
    yaml_file = os.path.basename(data_dir) + '.yaml'
    yaml_path = os.path.join(os.path.dirname(data_dir), yaml_file)
    
    if os.path.exists(yaml_path):
        with open(yaml_path) as f:
            return yaml.safe_load(f)
    return None

# Use it
metadata = get_experiment_metadata('data_files/raw/invert/My_Experiment/')
print(f"Purpose: {metadata['purpose']}")
```

## Status Values

- `planning`: Designing the experiment
- `running`: Currently executing
- `completed`: Finished successfully
- `failed`: Run failed (document what went wrong!)
- `archived`: Old experiment, kept for reference

## Tips

1. **Be honest about compromises**: "Used 1 spinor instead of 12 to save
   time" is valuable info
2. **Document failures**: Failed experiments teach lessons
3. **Link related work**: Mention previous experiments by name
4. **Keep results in the notebooks**: findings and next steps go in
   the set's Jupyter notebooks, next to the plots
5. **Version control**: Commit these YAML files with your code

## Full Tutorial

For more detailed guidance, see:
`docs/tutorials/experiment_logging_tutorial.md`

## Files in This Directory

- `experiment_metadata_template.yaml` - Blank template to copy
- `example_Zolotarev_cost_study.yaml` - Filled example
- `README.md` - This file
