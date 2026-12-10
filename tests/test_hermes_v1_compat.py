"""Offline regression checks for the installed Hermes plugin contract."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import tempfile
import os

spec = importlib.util.spec_from_file_location("compat_plugin", Path(__file__).resolve().parents[1] / "__init__.py", submodule_search_locations=[str(Path(__file__).resolve().parents[1])])
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)

class CompatibilityTests(unittest.TestCase):
    def test_native_egress_redactor_and_settings(self):
        from compat_plugin import host, core
        try:
            from agent.redact import redact_for_egress
        except ImportError:
            self.skipTest("requires a native Hermes runtime")
        self.assertEqual(host.egress_redactor()("Plain advice"), "Plain advice")
        self.assertIsNotNone(host.egress_redactor()("Bearer synthetic-fixture-secret"))
        self.assertNotIn("synthetic-fixture-secret", host.egress_redactor()("Bearer synthetic-fixture-secret"))
        settings = core.Settings.load(lambda k, default: 0 if k == "max_calls_per_turn" else default)
        self.assertGreater(settings.max_calls_per_turn, 0)
