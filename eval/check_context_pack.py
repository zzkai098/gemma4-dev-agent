#!/usr/bin/env python3
"""CPU integration checks for the repaired context-pack, without ADK or a model.

Run: python -B eval/check_context_pack.py
Uses disposable Git repositories, including a worktree and a simulated ADK wrapper.
These checks do not establish compatibility with the real scoring harness.
"""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "agent/bundles/a22_context_pack_repair"
SCRIPT = BUNDLE / "skills/context-pack/scripts/pack.py"


class ContextPackChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory(prefix="a22-context-pack-")
        cls.base = Path(cls.scratch.name).resolve()
        # Limit automatic recursive cleanup to the directory created for this run.
        assert cls.base.parent == Path(tempfile.gettempdir()).resolve()
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.repo = cls.base / "repository with spaces"
        cls.skill_cwd = cls.base / "temporary skill copy"
        cls.skill_cwd.mkdir()
        cls.git("init", "--quiet", str(cls.repo))
        (cls.repo / "pkg").mkdir()
        (cls.repo / "tests").mkdir()
        (cls.repo / "pkg/module.py").write_text(
            'def required_symbol(value):\n    return value + 1\n\n'
            'def caller():\n    return required_symbol(2)\n', encoding="utf-8")
        (cls.repo / "tests/test_module.py").write_text(
            'from pkg.module import required_symbol\n\n'
            'def test_required_symbol():\n    assert required_symbol(2) == 3\n', encoding="utf-8")
        cls.git("-C", str(cls.repo), "add", ".")
        cls.git("-C", str(cls.repo), "-c", "user.name=Context Pack Checks",
                "-c", "user.email=context-pack@example.invalid",
                "-c", "commit.gpgsign=false", "-c", f"core.hooksPath={cls.base / 'no-hooks'}",
                "commit", "--quiet", "-m", "test fixture")
        cls.worktree = cls.base / "worktree with spaces"
        cls.git("-C", str(cls.repo), "worktree", "add", "--quiet", "--detach", str(cls.worktree))

    @staticmethod
    def git(*args):
        return subprocess.run(["git", *args], check=True, capture_output=True,
                              text=True, encoding="utf-8", timeout=20)

    def call_script(self, *args):
        return subprocess.run([sys.executable, "-B", str(SCRIPT), *args], cwd=self.skill_cwd,
                              capture_output=True, text=True, encoding="utf-8", timeout=30)

    def run_wrapper(self, args, git_failure=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        before = Path.cwd()

        def wrapper():
            _orig_cwd = str(self.repo)  # ADK's original-directory wrapper local.
            os.chdir(self.skill_cwd)
            runpy.run_path(str(SCRIPT), run_name="__main__")

        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            stack.enter_context(patch.object(sys, "argv", [str(SCRIPT), *args]))
            if git_failure:
                def run_git(command, **kwargs):
                    if command[3] == "rev-parse":
                        return subprocess.CompletedProcess(command, 0, str(self.repo) + "\n", "")
                    if git_failure == "timeout":
                        raise subprocess.TimeoutExpired(command, kwargs["timeout"])
                    if git_failure == "missing":
                        raise FileNotFoundError("git is unavailable")
                    return subprocess.CompletedProcess(command, 128, "", "simulated git failure")
                stack.enter_context(patch.object(subprocess, "run", side_effect=run_git))
            code = 0
            try:
                wrapper()
            except SystemExit as exc:
                code = exc.code
            finally:
                os.chdir(before)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_explicit_repo_from_another_directory(self):
        result = self.call_script("--repo", str(self.repo), "--symbols", "required_symbol")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.startswith("CONTEXT_PACK_OK"))
        self.assertIn("pkg/module.py:1: def required_symbol", result.stdout)
        self.assertIn("tests/test_module.py", result.stdout)

    def test_no_match_is_empty_and_successful(self):
        result = self.call_script("--repo", str(self.repo), "--symbols", "absent_symbol_987654321")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.startswith("CONTEXT_PACK_EMPTY"))
        self.assertNotIn("CONTEXT_PACK_ERROR", result.stdout)

    def test_bad_explicit_repo_does_not_fall_back_to_wrapper_repo(self):
        wrong_repo = str(self.base / "missing repository")
        code, stdout, stderr = self.run_wrapper(["--repo", wrong_repo, "--symbols", "required_symbol"])
        self.assertEqual(code, 1)
        self.assertIn("CONTEXT_PACK_ERROR", stdout)
        self.assertIn("missing repository", stderr)
        self.assertIn("rc=", stderr)
        self.assertNotIn("CONTEXT_PACK_OK", stdout)

    def test_worktree_git_file(self):
        self.assertTrue((self.worktree / ".git").is_file())
        result = self.call_script("--repo", str(self.worktree), "--symbols", "required_symbol")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.startswith("CONTEXT_PACK_OK"))
        self.assertIn("pkg/module.py:1: def required_symbol", result.stdout)

    def test_original_cwd_wrapper_compatibility(self):
        code, stdout, stderr = self.run_wrapper(["--symbols", "required_symbol"])
        self.assertEqual(code, 0, stderr)
        self.assertTrue(stdout.startswith("CONTEXT_PACK_OK"))
        self.assertIn("pkg/module.py:1: def required_symbol", stdout)

    def test_git_failures_are_errors_instead_of_empty_packs(self):
        for failure, diagnostic in [("exit128", "rc=128"), ("timeout", "timed out"),
                                    ("missing", "cannot execute git")]:
            with self.subTest(failure=failure):
                code, stdout, stderr = self.run_wrapper(
                    ["--repo", str(self.repo), "--symbols", "required_symbol"], git_failure=failure)
                self.assertEqual(code, 1)
                self.assertIn("CONTEXT_PACK_ERROR", stdout)
                self.assertIn(diagnostic, stderr)
                self.assertNotIn("CONTEXT_PACK_EMPTY", stdout)
                self.assertNotIn("CONTEXT_PACK_OK", stdout)

    def test_script_leaves_both_source_trees_clean(self):
        for directory in [self.repo, self.worktree]:
            with self.subTest(directory=directory):
                result = self.call_script("--repo", str(directory), "--symbols", "required_symbol")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.git("-C", str(directory), "status", "--porcelain").stdout, "")

    def test_model_sampling_and_budgets_match_a14(self):
        original = ROOT / "agent/bundles/a14_context_pack"
        for relative in ["agent.yaml", "configs/sampling.yaml", "eval_config.yaml"]:
            with self.subTest(file=relative):
                self.assertEqual((BUNDLE / relative).read_bytes(), (original / relative).read_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=2)
