"""Repository lifetime regression tests; no training dependencies or network needed."""

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from data import repository_path


class RepositoryCleanupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.clones = []
        self.gen = types.ModuleType("gen")
        self.gen.clone = Mock(side_effect=self.clone)
        self.dependencies = {
            name: types.ModuleType(name)
            for name in ("torch", "client", "model", "nvflare",
                         "nvflare.app_opt", "nvflare.app_opt.pt",
                         "nvflare.app_opt.pt.recipes", "nvflare.app_opt.pt.recipes.fedavg",
                         "nvflare.recipe")
        }
        self.dependencies["gen"] = self.gen
        self.dependencies["client"].positive_int = int
        self.dependencies["model"].model_spec = Mock(return_value={})
        self.dependencies["model"].create_model = Mock()
        self.recipe = Mock()
        self.recipe.execute.return_value.get_result.return_value = str(self.root / "result")
        self.dependencies["nvflare.app_opt.pt.recipes.fedavg"].FedAvgRecipe = Mock(return_value=self.recipe)
        for name in ("SimEnv", "add_final_global_evaluation", "set_per_site_config"):
            setattr(self.dependencies["nvflare.recipe"], name, Mock())
        self.dependencies["torch"].load = Mock(return_value={})
        self.dependencies["torch"].save = lambda saved, path: path.write_text("checkpoint")
        modules = patch.dict(sys.modules, self.dependencies)
        modules.start()
        self.addCleanup(modules.stop)
        spec = importlib.util.spec_from_file_location("cleanup_test_job", Path(__file__).with_name("job.py"))
        self.job = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.job)
        self.job.region_count = Mock(return_value=100)
        # Keep checkpoint output inside the test's disposable directory.
        self.job.__file__ = str(self.root / "job.py")

    def existing(self, name):
        path = self.root / name
        (path / ".gen").mkdir(parents=True)
        (path / ".gen" / "gen.db").write_text("database")
        (path / "sentinel").write_text("keep me")
        return path

    def clone(self, url, *, path):
        self.clones.append(path)
        path.mkdir()
        (path / "partial-download").write_text("data")
        (path / ".gen").mkdir()
        (path / ".gen" / "gen.db").touch()

    def run_job(self, *args):
        with patch.object(sys, "argv", ["job.py", *map(str, args)]), patch("builtins.print"):
            self.job.main()

    def assert_preserved(self, *paths):
        for path in paths:
            self.assertEqual((path / "sentinel").read_text(), "keep me")
            self.assertEqual((path / ".gen" / "gen.db").read_text(), "database")

    def assert_downloads_removed(self):
        self.assertTrue(self.clones)
        for path in self.clones:
            self.assertFalse(path.parent.exists())

    def test_existing_repositories_survive_success_setup_and_training_failure(self):
        a, b = self.existing("a"), self.existing("b")
        for failure in (None, "setup", "training"):
            with self.subTest(failure=failure):
                self.job.create_model.side_effect = RuntimeError("setup") if failure == "setup" else None
                self.recipe.execute.side_effect = RuntimeError("training") if failure == "training" else None
                args = ("--org_a_repo", a, "--org_b_repo", b)
                if failure:
                    with self.assertRaisesRegex(RuntimeError, failure):
                        self.run_job(*args)
                else:
                    self.run_job(*args)
                self.assert_preserved(a, b)
                self.gen.clone.assert_not_called()

    def test_existing_a_survives_partial_clone_b_failure(self):
        a = self.existing("a")

        def fail(url, *, path):
            self.clone(url, path=path)
            raise RuntimeError("download")

        self.gen.clone.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "download"):
            self.run_job("--org_a_repo", a)
        self.assert_preserved(a)
        self.assert_downloads_removed()

    def test_temporary_downloads_removed_on_success_setup_and_training_failure(self):
        for failure in (None, "setup", "training"):
            with self.subTest(failure=failure):
                self.job.create_model.side_effect = RuntimeError("setup") if failure == "setup" else None
                self.recipe.execute.side_effect = RuntimeError("training") if failure == "training" else None
                if failure:
                    with self.assertRaisesRegex(RuntimeError, failure):
                        self.run_job()
                else:
                    self.run_job()
                self.assert_downloads_removed()

    def test_first_download_removed_when_second_clone_fails(self):
        def fail_second(url, *, path):
            self.clone(url, path=path)
            if len(self.clones) == 2:
                raise RuntimeError("download")

        self.gen.clone.side_effect = fail_second
        with self.assertRaisesRegex(RuntimeError, "download"):
            self.run_job()
        self.assertEqual(len(self.clones), 2)
        self.assert_downloads_removed()

    def test_explicit_invalid_paths_are_neither_cloned_nor_deleted(self):
        invalid = self.root / "unrelated"
        invalid.mkdir()
        (invalid / "sentinel").write_text("keep me")
        for path in (invalid, self.root / "missing"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Not an existing Gen repository"):
                self.run_job("--org_a_repo", path)
        self.assertEqual((invalid / "sentinel").read_text(), "keep me")
        self.assertFalse((self.root / "missing").exists())
        self.gen.clone.assert_not_called()

    def test_symlink_to_existing_repository_is_preserved(self):
        target = self.existing("target")
        link = self.root / "link"
        link.symlink_to(target, target_is_directory=True)
        with repository_path("unused", link) as path:
            self.assertEqual(path, target.resolve())
        self.assertTrue(link.is_symlink())
        self.assert_preserved(target)
        self.gen.clone.assert_not_called()


if __name__ == "__main__":
    unittest.main()
