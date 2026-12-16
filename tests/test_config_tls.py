import asyncio
import ssl

import httpx
import pytest

from voice_to_vrma import Config, VoiceToVRMA
from voice_to_vrma.pipeline import headers


@pytest.mark.parametrize('name', ['asr', 'llm', 'motion'])
def test_yaml_key_precedes_environment(tmp_path, monkeypatch, name):
    monkeypatch.setenv(f'{name.upper()}_API_KEY', 'stale-env')
    p = tmp_path / 'config.yaml'
    p.write_text(f'{name}:\n  api_key: "file-key"\n')
    ep = getattr(Config.load(p), name)
    assert ep.api_key == 'file-key'
    assert headers(ep) == {'Authorization': 'Bearer file-key'}
    assert 'file-key' not in repr(ep)


@pytest.mark.parametrize('value', ['', '  api_key: ""\n', '  api_key: null\n'])
def test_key_environment_fallback(tmp_path, monkeypatch, value):
    monkeypatch.setenv('ASR_API_KEY', 'env-key')
    p = tmp_path / 'config.yaml'
    p.write_text('asr:\n  model: whisper\n' + value)
    assert Config.load(p).asr.api_key == 'env-key'
    monkeypatch.delenv('ASR_API_KEY')
    assert Config.load(p).asr.api_key == ''


def test_nonstring_api_key(tmp_path):
    p = tmp_path / 'config.yaml'
    p.write_text('asr:\n  api_key: 1234\n')
    with pytest.raises(ValueError, match='api_key must be a string'):
        Config.load(p)


def test_owned_client_uses_system_tls_context(monkeypatch):
    original = httpx.AsyncClient
    context = ssl.create_default_context()
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)
    monkeypatch.setattr(ssl, 'create_default_context', lambda: context)
    monkeypatch.setattr(httpx, 'AsyncClient', create)
    async def run():
        async with VoiceToVRMA(Config()) as pipeline:
            assert pipeline.client is not None
        assert pipeline.client is None
    asyncio.run(run())
    assert calls == [{'follow_redirects': False, 'verify': context}]


def test_injected_client_is_not_changed():
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))) as client:
            async with VoiceToVRMA(Config(), client=client) as pipeline:
                assert pipeline.client is client
            assert not client.is_closed
    asyncio.run(run())
