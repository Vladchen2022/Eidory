import asyncio
import base64
from io import BytesIO
import time

from mcp import Client
from mcp.client.streamable_http import streamable_http_client
import httpx2
import numpy as np
import requests
import pytest
from mcp.types import ImageContent
from PIL import Image

from eidory.core.library_mcp import LibraryMCPServer, TOKEN_FILE, connection_token
from eidory.core.metadata_store import MetadataStore
from eidory.core.search_service import SearchService
from eidory.core.vector_index import VectorIndex


class QueryEncoder:
    model_name = "test"
    model_revision = "one"
    dim = 2

    def encode_text(self, text):
        return np.array({"街景": [1, 0], "彩色": [0, 1]}[text], dtype=np.float32)


@pytest.fixture
def library(tmp_path):
    store = MetadataStore(tmp_path / "library.sqlite3")
    store.initialize()
    root = tmp_path / "media"
    folder = store.ensure_collection_path(["黑白摄影"])
    nested = store.ensure_collection_path(["黑白摄影", "街头"])
    excluded = store.ensure_collection_path(["黑白摄影", "隐藏"])
    elsewhere = store.ensure_collection_path(["其他"])

    def index(name, collection, width, height, score, *, directory=root):
        directory.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (width, height), "orange").save(directory / name)
        source_folder = store.add_folder(str(directory))
        image_id, _ = store.upsert_image(
            folder_id=source_folder, file_path=str(directory / name), file_size=100,
            width=width, height=height, modified_time_ns=1, created_time_ns=None,
        )
        store.assign_images_to_collection([image_id], collection)
        store.upsert_embedding_success(
            image_id=image_id, model_name="test", model_revision="one",
            vector=np.array([score, np.sqrt(1 - score**2)], dtype=np.float32),
        )
        return image_id

    vertical = index("vertical.png", folder, 50, 100, 1.0)
    visible = index("visible.png", nested, 100, 50, 0.85)
    excluded_item = index("excluded.png", excluded, 100, 50, 0.95)
    local_hidden = root / "private"
    private_item = index("private.png", nested, 100, 50, 0.98, directory=local_hidden)
    other_item = index("outside.png", elsewhere, 100, 50, 0.99)
    trashed = index("removed.png", nested, 100, 50, 0.98)
    store.trash_images([trashed], "test")
    store.set_search_excluded_collection_ids([excluded])
    store.set_search_excluded_folder_prefixes([str(local_hidden)])
    store.add_tags_to_images([visible], ["逆光"])
    store.update_note(visible, "反差明显")
    search = SearchService(
        store=store, embedding_provider=QueryEncoder(),
        vector_index=VectorIndex(store, model_name="test", model_revision="one", embedding_dim=2),
    )
    return store, search, folder, visible, vertical, excluded_item, private_item, other_item, trashed


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    assert predicate()


def test_credentials_are_stable_and_private(tmp_path):
    token = connection_token(tmp_path)
    assert connection_token(tmp_path) == token
    path = tmp_path / TOKEN_FILE
    assert path.stat().st_mode & 0o777 == 0o600
    assert {entry.name for entry in tmp_path.iterdir()} == {TOKEN_FILE}


def test_authorized_tools_use_live_library_and_respect_scope(library):
    store, search, folder, visible, vertical, excluded, private, other, trashed = library
    available = True
    server = LibraryMCPServer(store, search, lambda: available, port=0)
    token = "fixture"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json, text/event-stream"}
    server.start(token)

    async def validate(mode):
        async with (
            httpx2.AsyncClient(headers=headers, trust_env=False) as http,
            Client(streamable_http_client(server.endpoint, http_client=http), mode=mode) as client,
        ):
            tools = await client.list_tools()
            assert {tool.name for tool in tools.tools} == {
                "list_folders", "search_images", "get_image", "show_results", "get_thumbnails",
                "refine_results", "find_similar_images", "prepare_reference_set", "save_reference_set",
            }
            assert {tool.name for tool in tools.tools if not tool.annotations.read_only_hint} == {
                "show_results", "save_reference_set",
            }
            assert all(not tool.annotations.destructive_hint for tool in tools.tools)
            folders = await client.call_tool("list_folders", {"query": "黑白摄影"})
            found = folders.structured_content
            assert found["folders"][0]["folder_id"] == folder
            assert "隐藏" not in str(found)
            result = await client.call_tool("search_images", {
                "query": "街景", "folder_id": folder, "orientation": "landscape", "limit": 5,
            })
            assert result.structured_content["searchable_count"] == 1
            assert [image["image_id"] for image in result.structured_content["images"]] == [visible]
            ranked = await client.call_tool("search_images", {"query": "街景", "limit": 1})
            assert ranked.structured_content["images"][0]["image_id"] == vertical
            assert ranked.structured_content["result_id"] != result.structured_content["result_id"]
            details = await client.call_tool("get_image", {"image_id": visible})
            assert details.structured_content["note"] == "反差明显"
            assert details.structured_content["tags"] == ["逆光"]
            assert "file_path" not in details.structured_content
            assert "黑白摄影 / 街头" in details.structured_content["folders"]
            for image_id in (excluded, private, trashed):
                missing = await client.call_tool("get_image", {"image_id": image_id})
                assert missing.is_error
            wrong_scope = await client.call_tool("search_images", {"query": "街景", "folder_id": 4567})
            assert wrong_scope.is_error
            oversized = await client.call_tool("search_images", {"query": "街景", "limit": 31})
            assert oversized.is_error

    try:
        wait_for(lambda: server.ready)
        denied = requests.get(server.endpoint, timeout=3)
        assert denied.status_code == 401
        denied_origin = requests.get(server.endpoint, headers={**headers, "Origin": "https://example.invalid"}, timeout=3)
        assert denied_origin.status_code == 403
        asyncio.run(validate("auto"))
        asyncio.run(validate("legacy"))
        available = False
        assert requests.get(server.endpoint, headers=headers, timeout=3).status_code == 503
    finally:
        server.stop()
        wait_for(lambda: not server.running)


def test_result_followups_thumbnails_selection_and_confirmed_save(library):
    store, search, folder, visible, vertical, excluded, private, other, trashed = library
    shown = []
    selection = [visible]
    notifications = []
    server = LibraryMCPServer(store, search, lambda: True, port=0, show_images=shown.extend,
                              selected_ids=lambda: selection, reference_saved=notifications.append)
    server.start("fixture")

    async def validate():
        async with (
            httpx2.AsyncClient(headers={"Authorization": "Bearer fixture"}, trust_env=False) as http,
            Client(streamable_http_client(server.endpoint, http_client=http), mode="legacy") as client,
        ):
            async def call(tool_name, **args):
                response = await client.call_tool(tool_name, args)
                assert not response.is_error, response.content
                return response.structured_content

            def ids(data):
                return [image["image_id"] for image in data["images"]]

            batch = await call("search_images", query="街景")
            assert ids(batch) == [vertical, other, visible]
            key = batch["result_id"]
            narrowed = await call("refine_results", result_id=key, include="彩色", include_strength=60)
            assert ids(narrowed) == [visible]
            less_similar = await call("refine_results", result_id=key, exclude="彩色", distinct_scenes=True)
            assert ids(less_similar) == [vertical]
            assert ids(await call("refine_results", result_id=less_similar["result_id"], exclude="彩色")) == [vertical]
            assert ids(await call("refine_results", result_id=key)) == ids(batch)

            requested = [visible, vertical]
            assert await call("show_results", result_id=key, image_ids=requested) == {"shown_count": 2}
            assert [image.id for image in shown] == requested
            thumbs = await client.call_tool("get_thumbnails", {"result_id": key, "image_ids": requested})
            assert ids(thumbs.structured_content) == requested
            assert all(image["preview_available"] for image in thumbs.structured_content["images"])
            pixels = next(item for item in thumbs.content if isinstance(item, ImageContent))
            assert pixels.mime_type == "image/jpeg"
            with Image.open(BytesIO(base64.b64decode(pixels.data))) as sheet:
                assert sheet.size == (528, 216)
                red, green, blue = sheet.getpixel((132, 116))
                assert red > green > blue
            assert str(store.database_path.parent) not in str(thumbs.structured_content)
            assert ids(await call("find_similar_images", folder_id=folder)) == [vertical]
            assert ids(await call("find_similar_images", image_id=vertical, limit=1)) == [other]
            selection.append(vertical)
            assert (await client.call_tool("find_similar_images", {})).is_error

            for inaccessible in (excluded, private, trashed):
                for name, args in [
                    ("show_results", {"image_ids": [inaccessible]}),
                    ("get_thumbnails", {"image_ids": [inaccessible]}),
                    ("find_similar_images", {"image_id": inaccessible}),
                    ("prepare_reference_set", {"name": "private", "image_ids": [inaccessible]}),
                ]:
                    assert (await client.call_tool(name, args)).is_error
            restricted = await call("search_images", query="街景", folder_id=folder)
            invalid = await client.call_tool("show_results", {"result_id": restricted["result_id"], "image_ids": [other]})
            assert invalid.is_error

            preview = await call("prepare_reference_set", name="战斗参考", result_id=key, image_ids=requested)
            assert ids(preview) == requested
            assert not store.list_temporary_projects(kind="search")
            assert (await client.call_tool("save_reference_set", {"confirmation_id": "wrong"})).is_error
            saved = await call("save_reference_set", confirmation_id=preview["confirmation_id"])
            assert saved["name"] == "战斗参考"
            assert store.temporary_project_image_ids(saved["project_id"]) == requested
            assert await call("save_reference_set", confirmation_id=preview["confirmation_id"]) == saved
            assert notifications == [saved]

            stale = await call("prepare_reference_set", name="过期清单", image_ids=[other])
            store.trash_images([other], "test-stale-mcp-preview")
            assert (await client.call_tool("save_reference_set", {"confirmation_id": stale["confirmation_id"]})).is_error
            assert len(store.list_temporary_projects(kind="search")) == 1
            assert ids(await call("refine_results", result_id=key)) == [vertical, visible]

    try:
        wait_for(lambda: server.ready)
        asyncio.run(validate())
    finally:
        server.stop()
        wait_for(lambda: not server.running)
