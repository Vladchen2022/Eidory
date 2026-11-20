# Eidory

Eidory is a local-first macOS image and reference library for illustration, visual
research, and creative projects. Search a local library by what appears in the
image, refine results in conversation, and collect references on project boards.

**Current version 0.1.49** · Python and PySide6 · SQLite library

## Get started

Run from source on **macOS with Python 3.11 or newer**. Install `ffmpeg` for
video thumbnails. Model services are optional for library browsing and manual
metadata filters.

```bash
git clone https://github.com/Vladchen2022/Eidory.git
cd Eidory
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
eidory
```

You can also launch with `python -m eidory` or use `./run_eidory.sh` after setup.
For a standalone bundle, see [Build and test](#build-and-test).

1. In the left sidebar, open **Library** (`图库`) and use the **Import** (`导入`) menu.
   **Import Folder** (`导入文件夹`) indexes a directory tree in place. **Import
   Images** (`导入图片`) copies selected files into the chosen library folder's
   directory under `~/Pictures/Eidory Imports/`.
2. Open **Background Tasks → Index and Recognition** (`后台任务 → 索引与识别`)
   and start semantic indexing with `开始索引`. The default model downloads on
   first use unless its files are already cached.
3. Enter a description in **Keep** (`保留`) or **Exclude** (`排除`) above the image
   wall and press Return. Double-click a result for the full preview.

Supported images include **JPG, JPEG, PNG, and WebP**. Video formats include
**MP4, MOV, M4V, AVI, MKV, and WebM**. Semantic indexing and AI image operations
apply to supported still images.

## Search the library

Use the scope selector above the wall to search the whole library, selected
folders, or a fixed set of results. The quick Keep and Exclude fields search
visual content. **Add Filter** (`添加筛选项…`) adds separate conditions for
keywords, similar images, color, folders, user tags, file type, orientation,
size, status, annotations, and AI labels.

- Conditions within a group can require **all** or **any** matches. Keep groups
  admit matching images. Exclude groups remove their matches from the result.
- Semantic, color, and similar-image filters have a **loose to strict** slider.
  Strength controls how selective a match is within the search scope. Color
  describes the whole image's color tendency.
- Save reusable rules or the current batch through `保存搜索`. Saved batches
  appear in **Projects → Search Result Sets** (`项目 → 搜索结果集`).
- Use the context menu to jump to a result's library folder. Returning to the
  search restores the previous rules, scroll position, and selection.

AI label indexing runs separately from semantic indexing. In **Background
Tasks → Index and Recognition**, choose the folders to analyze and start the
scene or character label worker with a vision-capable model. Scene fields
include time, weather, lighting, shot scale, and camera angle. Character fields
cover gender and age group. A required AI tag matches existing completed labels,
so label coverage affects the number of results.

### Find images in conversation

Start the LM Studio local server with a text model, set its URL and model in
**Settings → Models** (`设置 → 模型`), then open **Find** (`找图`) in the right
sidebar. Eidory uses the LM Studio connection for this panel. The default URL
is `http://localhost:1234/v1`. [LM Studio server setup](https://lmstudio.ai/docs/developer/core/server)

> 在「建筑参考」文件夹找 8 张偏冷蓝的横图，画面里要有行人，场景标签是夜晚，排除带「已用」标签的图片。

Use folder and user tag names from your own library. The panel shows the
actual scope, conditions, groups, and match strengths used. Conversational
search and structured MCP calls share the image wall's rules for visual
content, image color, folders, user tags, orientation, AI scene tags, and AI
character tags.

- Ask to refine the previous batch and use **Undo last refinement** to restore
  it. Refinement stays within that batch.
- Select one indexed image and ask for similar images.
- Use **Back to previous view** to return to the library. If the text model
  fails, **Search original text** runs the sentence as a semantic query.

### Connect Codex or LM Studio through MCP

In **Settings → MCP** (`设置 → MCP`), turn on **Enable local MCP**
(`启用本机 MCP`) and leave Eidory running. The app serves an authenticated
Streamable HTTP endpoint at `http://127.0.0.1:41845/mcp`.

- **Codex** — Choose **Copy Codex config** and add the generated
  `[mcp_servers.eidory]` entry to `~/.codex/config.toml`. Use `codex mcp list`
  to check the entry. [Codex MCP setup](https://developers.openai.com/codex/mcp)
- **LM Studio** — Choose **Copy LM Studio config**, open **Install → Edit
  mcp.json** in the integrations panel, and merge the `eidory` entry under
  `mcpServers`. Enable it in the chat that will use the library. [LM Studio MCP setup](https://lmstudio.ai/docs/app/mcp)

Both snippets contain the workspace's connection token. Keep them in local
client settings. Connected clients can search and refine results, fetch
numbered thumbnail sheets, read image details, and open a batch in Eidory's
image wall. They can also find pictures similar to the current selection.
A reference set is previewed first and saved under **Search Result Sets** after
confirmation. Opening a filtered MCP batch in Eidory also shows its applied
conditions in the right sidebar.

For a direct tool call, put grouped conditions in `search_images.filters`.
Pass the returned `result_id` to `refine_results` to narrow the same batch.

```json
{
  "limit": 8,
  "filters": {
    "keep": [
      {
        "match_mode": "all",
        "conditions": [
          {"kind": "semantic", "value": "soldiers in a battle scene"},
          {"kind": "orientation", "value": "landscape"},
          {"kind": "ai_scene", "field": "time_of_day", "value": "night"}
        ]
      }
    ]
  }
}
```

## Projects and image tools

- **Creative projects** organize a brief into editable nodes with separate
  search scopes and collected references. Use the stages `构思 → 找参考 → 已收集 → 看板`
  to move from planning to reference review. Boards support spatial arrangement,
  sections, text notes, and undo and redo. Project export packages references,
  board images, and an HTML and JSON report.
- **Semantic probes** use a text model to propose visual directions. Explore
  them in the library, collect useful references, and turn selected directions
  into project nodes.
- **Preview and comparison** support zoom, annotations, tone adjustments, and
  side-by-side review. `⌘W` closes the active window and `⌘M` minimizes it.
- **Image generation and editing** use a local ComfyUI installation with the
  required workflow models and nodes. Generate from a text prompt or add up to
  six library references with optional crops and notes. For masked editing,
  paint the area to change. A blank edit prompt uses the default instruction to
  remove text and fill in the background. Review candidates before saving a
  copy or adopting an edit as a replacement. [Preview AI workflows](docs/preview-ai-tools-20261108.md)
- **AI upscaling** uses SeedVR2 and supports single-image and batch jobs. Review
  results in **Background Tasks → AI Upscale** (`后台任务 → AI 放大`) before
  saving a copy or replacing a source. The preview prefers 4× when the output
  fits the 4,096-pixel long-edge limit and falls back to 2× when it fits.
- **Find a higher-resolution original** with `搜索高清图片（Google）…` in the
  image context menu. The browser search shares a temporary, metadata-free
  preview with Google Lens through a short-lived HTTPS tunnel. Drop a downloaded
  candidate onto the original thumbnail to compare and confirm a recoverable
  replacement. Optional in-app web candidates use a Google Cloud Vision API key
  stored in macOS Keychain. [Google Cloud Vision Web Detection](https://cloud.google.com/vision/docs/detecting-web)

## Models and services

| Feature | Setup |
| --- | --- |
| Semantic search and similar images | Local embeddings with `jinaai/jina-clip-v2` by default. The model loads custom code with `trust_remote_code=True`. [Jina CLIP v2 model card](https://huggingface.co/jinaai/jina-clip-v2) |
| Right-sidebar **Find** | LM Studio local server with a text model that can produce structured responses. [LM Studio structured output](https://lmstudio.ai/docs/developer/openai-compat/structured-output) |
| AI planning, semantic probes, and visual labels | Configure the provider in **Settings → Models**. Options include LM Studio, Ollama, OpenAI, DeepSeek, and a generic OpenAI-compatible endpoint. Visual labeling needs an image-capable provider and model. |
| Generation, masked editing, and upscaling | Run ComfyUI with the appropriate models and nodes. The default local service address is `http://127.0.0.1:8188`. |

The selected service determines where model requests are processed. Local
embedding search uses the local library index. Hosted providers receive the
text or images required for the selected AI operation.

## Data, recovery, and migration

The default workspace is `~/Library/Application Support/Eidory/`. It stores the
SQLite database `eidory.sqlite3`, thumbnails, AI candidates, replacement
backups, and the recycle bin. The active workspace can be moved through
**Settings → Backup and Migration** (`设置 → 备份与迁移`).

- **Library maintenance** supports file watching, rescanning, locating missing
  files, remapping a moved root, duplicate review, and selected-file or full
  folder-tree export.
- **Recycle Bin** (`回收站`) is at the bottom of the left folder list. Restoring
  an item recovers its library record, existing embeddings, and AI tags.
  Removing a library entry leaves its source file in place. **Delete Source
  File** moves the source into Eidory's recycle storage. **Delete Permanently**
  removes the record and any source copy held by the recycle bin.
- **Database backup** saves the SQLite database. For a move to another Mac, use
  **Workspace Migration** (`工作区迁移 / 换电脑…`) to carry the database, existing
  embeddings, tags, projects, thumbnails, and related files. Choose a full media
  copy or relink existing originals. Restore into a separate workspace before
  switching. API keys are omitted by default. [Workspace migration guide](docs/workspace-migration-20261104.md)
- **Appearance** (`设置 → 外观`) offers Warm Paper, White, and Dark Gray themes,
  along with interface density, font size, and language controls.

## Build and test

The macOS bundle build uses Xcode Command Line Tools to compile the native
overlay helper. Run the build script from the repository root.

```bash
./scripts/build_macos_app.sh
open dist/Eidory.app
```

Quit Eidory before installing in Applications.

```bash
python3 scripts/install_macos_app.py dist/Eidory.app
open /Applications/Eidory.app
```

Install the test dependencies in the source environment and run pytest.

```bash
source .venv/bin/activate
python -m pip install -e '.[test]'
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

The application uses PySide6 6.9.3. A focused regression run covers manual
filters, conversational search, the authenticated MCP endpoint, and the recycle
bin.

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q \
  tests/test_filter_workflow.py tests/test_conversation_search.py \
  tests/test_library_mcp.py tests/test_recycle_bin.py
```

## License

Eidory's source is available under the **PolyForm Noncommercial License 1.0.0**.
Commercial use requires a separate license from the copyright holder. [License](LICENSE)

Third-party models and services carry their own terms. The default Jina CLIP v2
weights use **CC BY-NC 4.0**. [Jina CLIP v2 model card](https://huggingface.co/jinaai/jina-clip-v2)
