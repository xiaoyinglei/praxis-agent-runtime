"""Exercise the attachment adapter over a real stdio MCP connection."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from praxis.adapters.browser_plugin.attachment import BrowserAttachment, BrowserAttachmentError


@pytest.fixture
def anyio_backend():
    return "asyncio"


_SERVER = """\
import json
import os
import sys
from pathlib import Path

assert sys.argv[1:] == [
    '--extension', '--browser', 'chrome', '--no-tab-group', '--codegen', 'none',
    '--image-responses', 'omit', '--ignore-roots', '--session-name', 'Praxis',
    '--snapshot-mode', 'none',
]
assert 'PLAYWRIGHT_MCP_EXTENSION_TOKEN' not in os.environ
assert 'NODE_OPTIONS' not in os.environ
assert len(os.fsencode(os.environ['TMPDIR'])) <= 60
assert Path.cwd() != Path(__file__).parent
case = Path(__file__).with_name('test-case').read_text()
url = 'https://example.test/path(1)'
for line in sys.stdin:
    message = json.loads(line)
    request_id = message.get('id')
    method = message['method']
    if request_id is None:
        continue
    if method == 'initialize':
        result = {'protocolVersion': message['params']['protocolVersion'],
                  'serverInfo': {'name': 'test', 'version': '1'}, 'capabilities': {'tools': {}}}
    elif method == 'tools/list':
        result = {'tools': [
            {'name': name, 'inputSchema': {'type': 'object'}}
            for name in ('browser_tabs', 'browser_snapshot', 'browser_click', 'browser_type',
                         'browser_take_screenshot')
        ]}
    else:
        assert method == 'tools/call', method
        params = message['params']
        tool, arguments = params['name'], params['arguments']
        if tool == 'browser_tabs':
            assert arguments == {'action': 'list'}
            if case == 'pending':
                continue
            if case == 'blank':
                url = 'about:blank'
            text = f'### Result\\n- 0: (current) [Fixture]({url})'
            if case == 'multiple':
                text += '\\n- 1: [Other](https://private.test/)'
        elif tool == 'browser_snapshot':
            assert arguments == {}
            text = f'### Page\\n- Page URL: {url}\\n### Snapshot\\n' + (
                '```yaml\\n- button "Inbox" [ref=e7]\\n- textbox [ref=f2e5]\\n```'
            )
        elif tool == 'browser_click':
            assert arguments == {'target': 'e7'}
            if case == 'external-navigation':
                url = 'https://different.test/'
            text = ''
        elif tool == 'browser_type':
            assert arguments == {'target': 'f2e5', 'text': 'draft', 'submit': False}
            text = ''
        elif tool == 'browser_take_screenshot':
            assert arguments == {'type': 'png', 'filename': 'praxis-viewport.png',
                                 'scale': 'css', 'fullPage': False}
            png = bytes.fromhex('89504e470d0a1a0a') + b'fixture'
            Path(arguments['filename']).write_bytes(png if case != 'large-image' else png * 1000)
            text = '### Result\\n- [Screenshot of viewport](praxis-viewport.png)'
        else:
            raise AssertionError(tool)
        result = {'content': [{'type': 'text', 'text': text}]}
    print(json.dumps({'jsonrpc': '2.0', 'id': request_id, 'result': result}), flush=True)
"""


def _fixture(tmp_path: Path, case: str) -> Path:
    root = tmp_path / "plugin"
    node = root / "playwright" / "driver" / "node"
    node.parent.mkdir(parents=True)
    node.symlink_to(sys.executable)
    script = root / "node_modules" / "@playwright" / "mcp" / "cli.js"
    script.parent.mkdir(parents=True)
    script.write_text(_SERVER)
    script.with_name("test-case").write_text(case)
    return root


@pytest.mark.anyio
async def test_one_shared_tab_only_exposes_snapshot_and_fixed_input_operations(tmp_path, monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_MCP_EXTENSION_TOKEN", "should not inherit")
    monkeypatch.setenv("NODE_OPTIONS", "should not inherit")
    browser = BrowserAttachment(_fixture(tmp_path, "single"))
    try:
        page = await browser.connect()
        assert (page.title, page.url) == ("Fixture", "https://example.test/path(1)")
        assert 'button "Inbox" [ref=e7]' in await browser.snapshot()
        assert await browser.screenshot() == b"\x89PNG\r\n\x1a\nfixture"
        with pytest.raises(BrowserAttachmentError, match="snapshot reference"):
            await browser.click('button:has-text("Inbox")')
        await browser.click("e7")
        await browser.type_text("f2e5", "draft")
    finally:
        await browser.aclose()
    with pytest.raises(BrowserAttachmentError, match="share"):
        await browser.snapshot()
    await browser.aclose()


@pytest.mark.anyio
async def test_attachment_screenshot_is_bounded(tmp_path, monkeypatch):
    from praxis.adapters.browser_plugin import attachment

    monkeypatch.setattr(attachment, "_MAX_SCREENSHOT_BYTES", 1024)
    browser = BrowserAttachment(_fixture(tmp_path, "large-image"))
    try:
        await browser.connect()
        with pytest.raises(BrowserAttachmentError) as error:
            await browser.screenshot()
        assert error.value.code == "browser_screenshot_too_large"
    finally:
        await browser.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["blank", "multiple"])
async def test_empty_or_multi_tab_selection_fails_closed(tmp_path, case):
    browser = BrowserAttachment(_fixture(tmp_path, case))
    try:
        with pytest.raises(BrowserAttachmentError) as error:
            await browser.connect()
        assert error.value.code == "browser_shared_tab_required"
        assert "private.test" not in str(error.value)
        with pytest.raises(BrowserAttachmentError):
            await browser.snapshot()
    finally:
        await browser.aclose()


@pytest.mark.anyio
async def test_cross_origin_click_requires_new_sharing_before_returning_page_content(tmp_path):
    browser = BrowserAttachment(_fixture(tmp_path, "external-navigation"))
    try:
        await browser.connect()
        await browser.snapshot()
        with pytest.raises(BrowserAttachmentError) as error:
            await browser.click("e7")
        assert error.value.code == "browser_shared_tab_changed"
        assert error.value.outcome_unknown
        with pytest.raises(BrowserAttachmentError):
            await browser.snapshot()
    finally:
        await browser.aclose()


@pytest.mark.anyio
async def test_pending_consent_can_be_cancelled_and_cleared(tmp_path):
    browser = BrowserAttachment(_fixture(tmp_path, "pending"))
    try:
        attempt = asyncio.create_task(browser.connect())
        await asyncio.sleep(0.1)
        assert not attempt.done()
        attempt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(attempt, 5)
    finally:
        await browser.aclose()
