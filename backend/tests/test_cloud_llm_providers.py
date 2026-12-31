"""Unit tests for Gemini, OpenRouter, Groq, and FreeLLMAPI LLM provider integrations."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.rag import llm_client
from app.rag.llm import classify_answer_source, generate_grounded_answer
from app.rag.llm_client import (
    call_freellmapi_chat,
    call_gemini_chat,
    call_groq_chat,
    call_llm_chat,
    call_openrouter_chat,
    get_active_llm_provider_name,
    get_freellmapi_status,
    get_gemini_status,
    get_groq_status,
    get_last_freellmapi_routed_via,
    get_openrouter_status,
    is_local_only_llm,
    list_groq_models,
    probe_freellmapi_status,
    validate_groq_model,
)


def _mock_response(payload: dict, *, headers: dict[str, str] | None = None, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.reason_phrase = "Error"
    resp.json.return_value = payload
    if status_code >= 400:
        req = httpx.Request("POST", "https://example.test/v1/chat/completions")
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            f"HTTP {status_code}", request=req, response=resp
        )
    else:
        resp.raise_for_status.return_value = None
    return resp


class CloudLLMProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._orig = {
            "llm_provider": settings.llm_provider,
            "gemini_api_key": settings.gemini_api_key,
            "gemini_model": settings.gemini_model,
            "gemini_base_url": settings.gemini_base_url,
            "gemini_max_tokens": settings.gemini_max_tokens,
            "openrouter_api_key": settings.openrouter_api_key,
            "openrouter_model": settings.openrouter_model,
            "openrouter_base_url": settings.openrouter_base_url,
            "openrouter_max_tokens": settings.openrouter_max_tokens,
            "openrouter_site_url": settings.openrouter_site_url,
            "openrouter_app_name": settings.openrouter_app_name,
            "groq_api_key": settings.groq_api_key,
            "groq_model": settings.groq_model,
            "groq_base_url": settings.groq_base_url,
            "groq_max_tokens": settings.groq_max_tokens,
            "freellmapi_api_key": settings.freellmapi_api_key,
            "freellmapi_model": settings.freellmapi_model,
            "freellmapi_base_url": settings.freellmapi_base_url,
            "freellmapi_max_tokens": settings.freellmapi_max_tokens,
        }
        llm_client._GROQ_MODELS_CACHE = (0.0, [])
        llm_client._FREELLMAPI_PROBE_CACHE = (0.0, "", "unknown")
        llm_client._LAST_FREELLMAPI_ROUTED_VIA = None

    def tearDown(self) -> None:
        for k, v in self._orig.items():
            setattr(settings, k, v)
        llm_client._GROQ_MODELS_CACHE = (0.0, [])
        llm_client._FREELLMAPI_PROBE_CACHE = (0.0, "", "unknown")
        llm_client._LAST_FREELLMAPI_ROUTED_VIA = None

    # --- Gemini & OpenRouter regressions ---

    def test_gemini_chat_request_and_thought_filtering(self) -> None:
        settings.gemini_api_key = "test-gemini-secret"
        settings.gemini_model = "models/gemini-2.5-flash"
        settings.gemini_base_url = "https://generativelanguage.googleapis.com/v1beta"

        mock_post = _mock_response(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {"text": "PM-KISAN provides Rs. 6000 per year."},
                            ]
                        }
                    }
                ]
            }
        )
        with patch("app.rag.llm_client.httpx.post", return_value=mock_post) as mocked:
            text, provider = call_gemini_chat(
                system_prompt="Be concise.",
                user_prompt="Tell me about PM-KISAN.",
                temperature=0.1,
            )

        self.assertEqual(text, "PM-KISAN provides Rs. 6000 per year.")
        self.assertEqual(provider, "gemini:models/gemini-2.5-flash")
        self.assertEqual(
            mocked.call_args.args[0],
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
        )
        self.assertEqual(mocked.call_args.kwargs["headers"]["x-goog-api-key"], "test-gemini-secret")

    def test_openrouter_chat_request_and_headers(self) -> None:
        settings.openrouter_api_key = "test-openrouter-secret"
        settings.openrouter_model = "openrouter/auto"
        settings.openrouter_base_url = "https://openrouter.ai/api/v1"
        settings.openrouter_site_url = "https://example.org"
        settings.openrouter_app_name = "NAMI Test"

        mock_post = _mock_response(
            {
                "model": "google/gemini-2.5-flash",
                "choices": [{"message": {"content": "Eligible farmers receive Rs. 6000."}}],
            }
        )
        with patch("app.rag.llm_client.httpx.post", return_value=mock_post) as mocked:
            text, provider = call_openrouter_chat(
                system_prompt="Use sources only.",
                user_prompt="How much?",
                temperature=0.2,
            )

        self.assertEqual(text, "Eligible farmers receive Rs. 6000.")
        self.assertEqual(provider, "openrouter:google/gemini-2.5-flash")
        self.assertEqual(mocked.call_args.args[0], "https://openrouter.ai/api/v1/chat/completions")
        headers = mocked.call_args.kwargs["headers"]
        self.assertEqual(headers["Authorization"], "Bearer test-openrouter-secret")
        self.assertEqual(headers["HTTP-Referer"], "https://example.org")
        self.assertEqual(headers["X-Title"], "NAMI Test")

    def test_openrouter_multipart_content_extraction(self) -> None:
        settings.openrouter_api_key = "k"
        settings.openrouter_model = "openrouter/auto"
        mock_post = _mock_response(
            {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": "Part one. "},
                                {"type": "text", "text": "Part two."},
                            ]
                        }
                    }
                ]
            }
        )
        with patch("app.rag.llm_client.httpx.post", return_value=mock_post):
            text, provider = call_openrouter_chat(system_prompt="s", user_prompt="u")
        self.assertEqual(text, "Part one. Part two.")
        self.assertEqual(provider, "openrouter:openrouter/auto")

    # --- Groq tests ---

    def test_groq_request_auth_params_and_response_parsing(self) -> None:
        settings.groq_api_key = "gsk_test_secret_123"
        settings.groq_model = "llama-3.3-70b-versatile"
        settings.groq_base_url = "https://api.groq.com/openai/v1"
        settings.groq_max_tokens = 512

        mock_post = _mock_response(
            {
                "model": "llama-3.3-70b-versatile",
                "choices": [{"message": {"content": "Ration cards provide subsidized grain."}}],
            }
        )
        with patch("app.rag.llm_client.httpx.post", return_value=mock_post) as mocked:
            text, provider = call_groq_chat(
                system_prompt="Answer from sources.",
                user_prompt="What is a ration card?",
                temperature=0.1,
            )

        self.assertEqual(text, "Ration cards provide subsidized grain.")
        self.assertEqual(provider, "groq:llama-3.3-70b-versatile")
        self.assertEqual(mocked.call_args.args[0], "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(
            mocked.call_args.kwargs["headers"]["Authorization"],
            "Bearer gsk_test_secret_123",
        )
        body = mocked.call_args.kwargs["json"]
        self.assertEqual(body["max_completion_tokens"], 512)
        self.assertNotIn("max_tokens", body)
        self.assertNotIn("logprobs", body)
        self.assertNotIn("presence_penalty", body)
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertEqual(body["messages"][1]["role"], "user")

    def test_groq_timeout_and_http_errors_redact_secret(self) -> None:
        settings.groq_api_key = "gsk_super_secret"
        settings.groq_model = "nonexistent-model"

        with patch("app.rag.llm_client.httpx.post", side_effect=httpx.ReadTimeout("timeout")):
            with self.assertRaises(RuntimeError) as ctx:
                call_groq_chat(system_prompt="s", user_prompt="u")
        self.assertIn("timed out", str(ctx.exception).lower())

        err_404 = _mock_response(
            {"error": {"message": "Model not found for key gsk_super_secret"}},
            status_code=404,
        )
        with patch("app.rag.llm_client.httpx.post", return_value=err_404):
            with self.assertRaises(RuntimeError) as ctx:
                call_groq_chat(system_prompt="s", user_prompt="u")
        self.assertIn("404", str(ctx.exception))
        self.assertNotIn("gsk_super_secret", str(ctx.exception))

        err_429 = _mock_response(
            {"error": {"message": "Rate limit reached"}},
            status_code=429,
        )
        with patch("app.rag.llm_client.httpx.post", return_value=err_429):
            with self.assertRaises(RuntimeError) as ctx:
                call_groq_chat(system_prompt="s", user_prompt="u")
        self.assertIn("rate limit", str(ctx.exception).lower())

    def test_groq_model_catalogue_validation(self) -> None:
        settings.groq_api_key = "gsk_cat"
        mock_get = _mock_response(
            {"data": [{"id": "llama-3.3-70b-versatile"}, {"id": "openai/gpt-oss-20b"}]}
        )
        with patch("app.rag.llm_client.httpx.get", return_value=mock_get):
            models = list_groq_models(force_refresh=True)
            ok_valid, _ = validate_groq_model("openai/gpt-oss-20b")
            ok_invalid, _ = validate_groq_model("retired-model-xyz")
        self.assertEqual(models, ["llama-3.3-70b-versatile", "openai/gpt-oss-20b"])
        self.assertTrue(ok_valid)
        self.assertFalse(ok_invalid)

    # --- FreeLLMAPI tests ---

    def test_freellmapi_request_auto_model_and_routed_via_header(self) -> None:
        settings.freellmapi_api_key = "flm_unified_secret"
        settings.freellmapi_model = "auto"
        settings.freellmapi_base_url = "http://localhost:3001/v1"

        mock_post = _mock_response(
            {
                "model": "auto:fast",
                "choices": [{"message": {"content": "Senior citizen pension starts at age 60."}}],
            },
            headers={"X-Routed-Via": "groq/openai/gpt-oss-20b"},
        )
        with patch("app.rag.llm_client.httpx.post", return_value=mock_post) as mocked:
            text, provider = call_freellmapi_chat(
                system_prompt="Be clear.",
                user_prompt="Pension age?",
            )

        self.assertEqual(text, "Senior citizen pension starts at age 60.")
        self.assertEqual(provider, "freellmapi:auto:fast")
        self.assertEqual(get_last_freellmapi_routed_via(), "groq/openai/gpt-oss-20b")
        self.assertEqual(mocked.call_args.args[0], "http://localhost:3001/v1/chat/completions")
        self.assertEqual(
            mocked.call_args.kwargs["headers"]["Authorization"],
            "Bearer flm_unified_secret",
        )
        self.assertEqual(mocked.call_args.kwargs["json"]["model"], "auto")

    def test_freellmapi_errors_and_probe_status(self) -> None:
        settings.freellmapi_api_key = "flm_secret"
        settings.freellmapi_base_url = "http://localhost:3001/v1"

        with patch("app.rag.llm_client.httpx.post", side_effect=httpx.ConnectError("refused")):
            with self.assertRaises(RuntimeError) as ctx:
                call_freellmapi_chat(system_prompt="s", user_prompt="u")
        self.assertIn("unreachable", str(ctx.exception).lower())
        self.assertNotIn("flm_secret", str(ctx.exception))

        mock_401 = _mock_response({"error": {"message": "Invalid API key"}}, status_code=401)
        with patch("app.rag.llm_client.httpx.post", return_value=mock_401):
            with self.assertRaises(RuntimeError) as ctx:
                call_freellmapi_chat(system_prompt="s", user_prompt="u")
        self.assertIn("authentication failed", str(ctx.exception).lower())

        with patch("app.rag.llm_client.httpx.get", return_value=_mock_response({}, status_code=200)):
            self.assertEqual(probe_freellmapi_status(force_refresh=True), "connected")
        with patch("app.rag.llm_client.httpx.get", return_value=_mock_response({}, status_code=401)):
            self.assertEqual(probe_freellmapi_status(force_refresh=True), "auth_failed")
        with patch("app.rag.llm_client.httpx.get", side_effect=httpx.ConnectError("down")):
            self.assertEqual(probe_freellmapi_status(force_refresh=True), "unreachable")

    def test_missing_keys_raise_for_groq_and_freellmapi(self) -> None:
        settings.groq_api_key = ""
        settings.freellmapi_api_key = ""
        with self.assertRaises(RuntimeError):
            call_groq_chat(system_prompt="s", user_prompt="u")
        with self.assertRaises(RuntimeError):
            call_freellmapi_chat(system_prompt="s", user_prompt="u")

    # --- Unified routing, priority, fallback & redaction ---

    def test_auto_priority_and_full_fallback_chain(self) -> None:
        settings.llm_provider = "auto"
        settings.gemini_api_key = "g-key"
        settings.gemini_model = "gemini-2.5-flash"
        settings.openrouter_api_key = "or-key"
        settings.openrouter_model = "openrouter/auto"
        settings.groq_api_key = "gr-key"
        settings.groq_model = "llama-3.3-70b-versatile"
        settings.freellmapi_api_key = "flm-key"
        settings.freellmapi_model = "auto"

        self.assertEqual(get_active_llm_provider_name(), "gemini:gemini-2.5-flash")

        # Gemini -> OpenRouter -> Groq
        with (
            patch("app.rag.llm_client.call_gemini_chat", side_effect=RuntimeError("g down")),
            patch("app.rag.llm_client.call_openrouter_chat", side_effect=RuntimeError("or down")),
            patch("app.rag.llm_client.call_groq_chat", return_value=("from-groq", "groq:llama-3.3-70b-versatile")),
            patch("app.rag.llm_client.call_freellmapi_chat") as flm_mock,
            patch("app.rag.llm_client.call_local_ollama_chat") as ollama_mock,
        ):
            text, prov = call_llm_chat(system_prompt="s", user_prompt="u")
        self.assertEqual((text, prov), ("from-groq", "groq:llama-3.3-70b-versatile"))
        flm_mock.assert_not_called()
        ollama_mock.assert_not_called()

        # Groq fails -> FreeLLMAPI succeeds
        with (
            patch("app.rag.llm_client.call_gemini_chat", side_effect=RuntimeError("g down")),
            patch("app.rag.llm_client.call_openrouter_chat", side_effect=RuntimeError("or down")),
            patch("app.rag.llm_client.call_groq_chat", side_effect=RuntimeError("gr 429")),
            patch("app.rag.llm_client.call_freellmapi_chat", return_value=("from-flm", "freellmapi:auto")),
            patch("app.rag.llm_client.call_local_ollama_chat") as ollama_mock,
        ):
            text, prov = call_llm_chat(system_prompt="s", user_prompt="u")
        self.assertEqual((text, prov), ("from-flm", "freellmapi:auto"))
        ollama_mock.assert_not_called()

        # FreeLLMAPI also fails -> Ollama succeeds
        with (
            patch("app.rag.llm_client.call_gemini_chat", side_effect=RuntimeError("g down")),
            patch("app.rag.llm_client.call_openrouter_chat", side_effect=RuntimeError("or down")),
            patch("app.rag.llm_client.call_groq_chat", side_effect=RuntimeError("gr 429")),
            patch("app.rag.llm_client.call_freellmapi_chat", side_effect=RuntimeError("flm down")),
            patch("app.rag.llm_client.call_local_ollama_chat", return_value=("from-ollama", "ollama:qwen3:1.7b")),
        ):
            text, prov = call_llm_chat(system_prompt="s", user_prompt="u")
        self.assertEqual((text, prov), ("from-ollama", "ollama:qwen3:1.7b"))

    def test_explicit_provider_selection_and_disabled_mode(self) -> None:
        settings.gemini_api_key = "g-key"
        settings.openrouter_api_key = "or-key"
        settings.groq_api_key = "gr-key"
        settings.freellmapi_api_key = "flm-key"

        settings.llm_provider = "groq"
        self.assertEqual(get_active_llm_provider_name(), f"groq:{settings.groq_model}")
        self.assertFalse(is_local_only_llm())
        with (
            patch("app.rag.llm_client.call_gemini_chat") as g_mock,
            patch("app.rag.llm_client.call_groq_chat", return_value=("ok", "groq:x")),
        ):
            _, prov = call_llm_chat(system_prompt="s", user_prompt="u")
        self.assertEqual(prov, "groq:x")
        g_mock.assert_not_called()

        settings.llm_provider = "freellmapi"
        self.assertEqual(get_active_llm_provider_name(), f"freellmapi:{settings.freellmapi_model}")
        self.assertFalse(is_local_only_llm())
        with (
            patch("app.rag.llm_client.call_groq_chat") as gr_mock,
            patch("app.rag.llm_client.call_freellmapi_chat", return_value=("ok", "freellmapi:auto")),
        ):
            _, prov = call_llm_chat(system_prompt="s", user_prompt="u")
        self.assertEqual(prov, "freellmapi:auto")
        gr_mock.assert_not_called()

        settings.llm_provider = "local_extractive"
        self.assertEqual(get_active_llm_provider_name(), "local-grounded-extractive")
        self.assertTrue(is_local_only_llm())
        with self.assertRaises(RuntimeError):
            call_llm_chat(system_prompt="s", user_prompt="u")

    def test_status_helpers_do_not_expose_secrets(self) -> None:
        settings.gemini_api_key = "SUPER_SECRET_GEMINI"
        settings.openrouter_api_key = "SUPER_SECRET_OR"
        settings.groq_api_key = "SUPER_SECRET_GROQ"
        settings.freellmapi_api_key = "SUPER_SECRET_FLM"
        statuses = {
            "gemini": get_gemini_status(),
            "openrouter": get_openrouter_status(),
            "groq": get_groq_status(),
            "freellmapi": get_freellmapi_status(probe=False),
        }
        for name, st in statuses.items():
            self.assertTrue(st["configured"], name)
        blob = str(statuses)
        for secret in ("SUPER_SECRET_GEMINI", "SUPER_SECRET_OR", "SUPER_SECRET_GROQ", "SUPER_SECRET_FLM"):
            self.assertNotIn(secret, blob)

    def test_classify_answer_source_for_all_providers(self) -> None:
        for prov in (
            "gemini:gemini-2.5-flash",
            "openrouter:openrouter/auto",
            "groq:llama-3.3-70b-versatile",
            "freellmapi:auto",
            "general:groq:llama-3.3-70b-versatile",
            "general:freellmapi:auto:fast",
            "dual:groq:openai/gpt-oss-20b",
            "dual:freellmapi:auto:smart",
            "ollama:qwen3:1.7b",
        ):
            self.assertEqual(classify_answer_source(prov), "llm", f"Failed for {prov}")

    def test_generate_grounded_answer_enforces_numeric_grounding(self) -> None:
        settings.llm_provider = "groq"
        settings.groq_api_key = "gr-key"
        chunks = [
            {
                "document_name": "pm_kisan.md",
                "section": "Benefits",
                "text": "PM-KISAN transfers Rs. 6000 per year in three installments of Rs. 2000.",
            }
        ]
        with patch(
            "app.rag.llm.call_llm_chat",
            return_value=("PM-KISAN gives Rs. 6000 yearly in installments of Rs. 2000.", "groq:llama-3.3-70b-versatile"),
        ):
            ans, prov = generate_grounded_answer("How much?", chunks, [], "en", False)
        self.assertEqual(prov, "groq:llama-3.3-70b-versatile")
        self.assertIn("6000", ans)

        with patch(
            "app.rag.llm.call_llm_chat",
            return_value=("PM-KISAN gives Rs. 99999 per year.", "groq:llama-3.3-70b-versatile"),
        ):
            _, prov_bad = generate_grounded_answer("How much?", chunks, [], "en", False)
        self.assertEqual(prov_bad, "local-grounded-extractive")

    def test_health_endpoint_reports_all_providers_without_secrets(self) -> None:
        settings.llm_provider = "freellmapi"
        settings.gemini_api_key = "secret-gemini"
        settings.openrouter_api_key = ""
        settings.groq_api_key = "secret-groq"
        settings.freellmapi_api_key = "secret-flm"
        settings.freellmapi_model = "auto:fast"
        llm_client._LAST_FREELLMAPI_ROUTED_VIA = "gemini/gemini-2.5-flash"

        with (
            patch("app.rag.llm_client.probe_freellmapi_status", return_value="connected"),
            TestClient(app) as client,
        ):
            resp = client.get("/api/health")

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertFalse(data["local_only"])
        self.assertEqual(data["llm_provider"], "freellmapi:auto:fast")
        self.assertTrue(data["gemini"]["configured"])
        self.assertFalse(data["gemini"]["enabled"])
        self.assertFalse(data["openrouter"]["configured"])
        self.assertTrue(data["groq"]["configured"])
        self.assertTrue(data["freellmapi"]["configured"])
        self.assertTrue(data["freellmapi"]["active"])
        self.assertEqual(data["freellmapi"]["status"], "connected")
        self.assertEqual(data["freellmapi"]["last_routed_via"], "gemini/gemini-2.5-flash")
        for secret in ("secret-gemini", "secret-groq", "secret-flm"):
            self.assertNotIn(secret, resp.text)


if __name__ == "__main__":
    unittest.main()
