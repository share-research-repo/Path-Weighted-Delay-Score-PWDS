"""Reproduce the PWDS benchmark study, or evaluate a single PSPLIB instance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

# Set threads before importing numerical libraries, including worker processes.
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

ROOT = Path(__file__).resolve().parent
STEPS = ('scheduling', 'displacement', 'ranking', 'regression', 'reporting')


def check_inputs(data):
    expected = json.loads((data / 'input_checksums.json').read_text())
    for name, digest in expected.items():
        path = data / name
        if not path.exists():
            raise FileNotFoundError(f'Missing {path}. See README.md for benchmark files.')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Input checksum differs from the study snapshot: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', choices=('all', *STEPS), default='all',
                        help='Run all calculations (default) or one named task using existing outputs.')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--jobs', type=int, default=4, help='Parallel regression workers.')
    parser.add_argument('--example', nargs='?', const='J3038_9',
                        help='Evaluate the worked example, or specify a .sm file.')
    parser.add_argument('--rule', default='RSM-A')
    parser.add_argument('--scheme', choices=('SSGS', 'PSGS'), default='SSGS')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O to retain all verification assertions.')
    if args.jobs < 1:
        parser.error('--jobs must be positive.')
    data, out = args.data.resolve(), args.output.resolve()
    if args.example:
        from displacement import evaluate_example
        from scheduling import RULE_IDS
        if args.rule not in RULE_IDS:
            parser.error(f'Unknown priority rule: {args.rule}')
        if args.example == 'J3038_9':
            with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(data / 'j30_sm_dataset.zip') as z:
                name = next(n for n in z.namelist() if Path(n).name.lower() == 'j3038_9.sm')
                file = Path(temp) / Path(name).name
                file.write_bytes(z.read(name))
                result = evaluate_example(file, args.rule, args.scheme)
        else:
            result = evaluate_example(Path(args.example), args.rule, args.scheme)
        print(json.dumps(result, indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    steps = STEPS if args.step == 'all' else (args.step,)
    if args.step == 'all' and any(out.iterdir()):
        raise FileExistsError('Use a new output folder for a complete run, or --step to continue.')
    for step in steps:
        print(f'\n=== {step.capitalize()} ===', flush=True)
        if step == 'scheduling':
            from scheduling import generate_schedules, verify_experiment
            check_inputs(data)
            generate_schedules(data, out / 'schedules')
            verify_experiment(data, out / 'schedules', out)
            shutil.make_archive(str(out / 'schedules'), 'zip', root_dir=out, base_dir='schedules')
        elif step == 'displacement':
            from displacement import evaluate_displacement
            evaluate_displacement(out / 'schedules.zip', out)
        elif step == 'ranking':
            from analysis import compare_schedules
            compare_schedules(out)
        elif step == 'regression':
            from analysis import fit_models
            fit_models(out / 'displacement/master_schedule_dataset.csv.gz', out / 'regression', jobs=args.jobs)
        elif step == 'reporting':
            from reporting import export_results
            export_results(data, out)
    print(f'Finished. Results: {out}', flush=True)


if __name__ == '__main__':
    main()
