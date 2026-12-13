import importlib.util
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plugin_under_test", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)

import json
from types import SimpleNamespace
from plugin_under_test import core

class AdvisorTests(unittest.TestCase):
    def test_registration_and_default_disabled(self):
        ctx = Mock()
        plugin.register(ctx)
        ctx.register_skill.assert_called_once()
        self.assertTrue(ctx.register_skill.call_args.args[1].is_file())
        self.assertEqual(ctx.register_auxiliary_task.call_args.args[0], "advisor_review")
        self.assertEqual(ctx.register_tool.call_args.kwargs["name"], "advisor")
        self.assertFalse(core.Settings().enabled)
        self.assertFalse(core.Settings.load(lambda key, default: default).enabled)
    def test_no_call_when_redaction_unavailable(self):
        llm = Mock()
        stats = Mock()
        advisor = core.Advisor(llm=llm, settings_loader=lambda:core.Settings(enabled=True),
                               stats=stats, redactor=lambda text:None)
        result = json.loads(advisor.consult({"question":"private test"},session_id="test"))
        self.assertIn("error",result)
        llm.complete.assert_not_called()
        self.assertNotIn("private test", str(stats.record.call_args))
    def test_no_call_when_disabled(self):
        llm = Mock()
        advisor = core.Advisor(llm=llm, settings_loader=core.Settings,
                               stats=Mock(), redactor=lambda text:text)
        self.assertIn("error", json.loads(advisor.consult({},session_id="test")))
        llm.complete.assert_not_called()
    def test_review_routes_and_redacts_reply(self):
        llm=Mock()
        llm.complete.return_value=SimpleNamespace(text="reply marker",provider="fixture",model="reviewer",usage=None)
        stats=Mock()
        advisor=core.Advisor(llm=llm,settings_loader=lambda:core.Settings(enabled=True),stats=stats,
                            redactor=lambda text:text.replace("reply marker","[redacted]"))
        result=json.loads(advisor.consult({"question":"synthetic question"},session_id="fixture"))
        self.assertEqual(result["advice"],"[redacted]")
        self.assertEqual(llm.complete.call_args.kwargs["task"],"advisor_review")
        self.assertNotIn("reply marker",str(stats.record.call_args))
        self.assertNotIn("synthetic question",str(stats.record.call_args))
    def test_provider_exception_is_not_exposed(self):
        llm=Mock()
        llm.complete.side_effect=RuntimeError("synthetic confidential detail")
        stats=Mock()
        advisor=core.Advisor(llm=llm,settings_loader=lambda:core.Settings(enabled=True),stats=stats,
                             redactor=lambda text:text)
        result=advisor.consult({},session_id="fixture")
        self.assertIn("error",json.loads(result))
        self.assertNotIn("synthetic confidential detail",result)
        self.assertNotIn("synthetic confidential detail",str(stats.record.call_args))

class ProfileRouteTests(unittest.TestCase):
    def test_aux_task_matches_platform_toolset_and_status(self):
        ctx = Mock()
        cfg = {"route": "audit_advisor", "report_guidance": "Report decisions.", "enabled": True}
        ctx.get_config.side_effect = lambda key, default: cfg.get(key, default)
        plugin.register(ctx)
        self.assertEqual(ctx.register_auxiliary_task.call_args.args[0], "audit_advisor")
        self.assertEqual(ctx.register_tool.call_args.kwargs["toolset"], "audit_advisor")
        self.assertTrue(ctx.register_system_prompt_section.call_args.args[1]({}).endswith("Report decisions."))

    def test_unrelated_task_name_is_rejected(self):
        ctx = Mock()
        ctx.get_config.side_effect = lambda key, default: "other" if key == "route" else default
        plugin.register(ctx)
        self.assertEqual(ctx.register_auxiliary_task.call_args.args[0], "advisor_review")
