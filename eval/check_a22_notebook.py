"""CPU checks for the additive A22 notebook generator; no live Kaggle calls."""
import ast
import csv
import json
from pathlib import Path
import random
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
module = runpy.run_path(str(ROOT / 'finetune/kaggle/make_a22_notebook.py'))
definitions = ast.parse(module['PREFLIGHT'])
definitions.body = [node for node in definitions.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
runtime = {}
exec(compile(definitions, 'preflight_definitions', 'exec'), runtime)


class A22NotebookChecks(unittest.TestCase):
    def test_python_version_error_precedes_installation(self):
        runtime['check_python']((3, 12, 1))
        with self.assertRaisesRegex(RuntimeError, 'cp312 wheelhouse'):
            runtime['check_python']((3, 13, 0))

    def test_missing_resources_are_listed_together(self):
        with tempfile.TemporaryDirectory(prefix='a22-input-test-') as directory:
            self.assertEqual(Path(directory).resolve().parent, Path(tempfile.gettempdir()).resolve())
            with self.assertRaises(RuntimeError) as error:
                runtime['locate_inputs'](module['MODEL'], Path(directory))
            for name in ['freshswe-py', 'gemma-4-developer-agent', 'wheelhouse',
                         'local-eval-wheels', 'local-eval-pythons', module['MODEL']]:
                self.assertIn(name, str(error.exception))

    def test_attached_resources_are_detected(self):
        with tempfile.TemporaryDirectory(prefix='a22-input-test-') as directory:
            root = Path(directory).resolve()
            self.assertEqual(root.parent, Path(tempfile.gettempdir()).resolve())
            for file in ['competitions/gemma-4-developer-agent/tasks.jsonl',
                         'datasets/fresh/tasks.jsonl', 'datasets/fresh/splits.json',
                         'datasets/wheels/adk_submission-0.2.13.whl',
                         'datasets/extra/inline_snapshot-1.whl',
                         'datasets/python/cpython-3.13-linux.tgz.bin',
                         f'models/google/{module["MODEL"]}/2/config.json']:
                path = root / file
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('', encoding='utf-8')
            (root / 'datasets/fresh/locks').mkdir()
            comp, fresh = runtime['locate_inputs'](module['MODEL'], root)
            self.assertEqual(comp, root / 'competitions/gemma-4-developer-agent')
            self.assertEqual(fresh, root / 'datasets/fresh')

    def test_gpu_and_driver_diagnostics(self):
        for names, success in [('NVIDIA L4\n' * 4, True), ('Tesla T4\n' * 2, False),
                               ('NVIDIA L40\n' * 4, False)]:
            with self.subTest(names=names), patch.object(subprocess, 'run',
                    return_value=subprocess.CompletedProcess([], 0, names, '')):
                if success:
                    self.assertEqual(len(runtime['check_gpu']()), 4)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'Expected 4 L4'):
                        runtime['check_gpu']()
        with patch.object(subprocess, 'run', side_effect=FileNotFoundError):
            with self.assertRaisesRegex(RuntimeError, 'GPU unavailable'):
                runtime['check_gpu']()

    def test_generated_files_have_correct_tasks_bundle_and_launch_config(self):
        directory = ROOT / 'outputs/kernels/g4da-eval-a22-ready'
        metadata = json.loads((directory / 'kernel-metadata.json').read_text(encoding='utf-8'))
        notebook = json.loads((directory / metadata['code_file']).read_text(encoding='utf-8'))
        settings = {}
        exec(''.join(notebook['cells'][1]['source']), settings)
        tasks = json.loads((ROOT / 'data/freshswe/splits.json').read_text())['issue']
        with (ROOT / 'data/freshswe/fresh_gold_check_issue.csv').open(encoding='utf-8-sig') as source:
            allowed = {row['instance_id'] for row in csv.DictReader(source)
                       if row['gold'] == 'True' and row['empty'] != 'True'}
        expected = [task for task in tasks if task in allowed]
        random.Random(1126).shuffle(expected)
        self.assertEqual(settings['TASKS'][:70], expected[:70])
        self.assertEqual(settings['N_TASKS'], 70)
        self.assertEqual(list(settings['VARIANTS']), ['a22_context_pack_repair'])
        files = settings['VARIANTS']['a22_context_pack_repair']['files']
        self.assertTrue(all('\\' not in name for name in files))
        for name in ['prompts/system.md', 'configs/sampling.yaml', 'eval_config.yaml',
                     'skills/context-pack/scripts/pack.py']:
            self.assertEqual(files[name], (ROOT / module['BUNDLE'] / name).read_text(encoding='utf-8'))
        self.assertEqual(metadata['id'], 'Yan_L11/g4da-eval-a22-ready')
        self.assertEqual(metadata['machine_shape'], 'NvidiaL4')
        self.assertFalse(metadata['enable_internet'])
        self.assertEqual(len(metadata['dataset_sources']), 4)
        original = runpy.run_path(str(ROOT / 'finetune/kaggle/make_collect_notebook.py'))
        self.assertEqual(metadata['docker_image'], original['DOCKER_IMAGE'])
        code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for index, source in enumerate(code):
            compile(source, f'cell_{index}', 'exec')
        self.assertLess(next(i for i, source in enumerate(code) if 'check_python(sys.version_info)' in source),
                        next(i for i, source in enumerate(code) if "'--force-reinstall'" in source))


if __name__ == '__main__':
    unittest.main(verbosity=2)
