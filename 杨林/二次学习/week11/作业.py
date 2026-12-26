

from __future__ import annotations


import json
import os
import subprocess
import sys
from pathlib import Path


import requests


PROJECT_ROOT = Path(__file__).resolve().parent




def _atomic_write_json(path: Path, data: dict | list) -> None:
    """原子写 JSON：先写临时文件再 replace，避免中途中断留下半个坏
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), 
    tmp.replace(path)




# 允许执行的 4 个入口脚本（digest_utils.py 是库，不允许当脚本直接跑
ALLOWED_SCRIPTS = {
    "fetch_feeds.py",
    "curate_candidates.py",
    "audit_digest.py",
    "mark_published.py",
}


# 每个脚本各自允许接收的命令行 flag（不在表里的参数一律拒绝）
ALLOWED_FLAGS: dict[str, set[str]] = {
    "fetch_feeds.py": {
        "--hours", "--sources", "--out-dir", "--out", "--arxiv-cats
        "--arxiv-query", "--hn-queries", "--timeout", "--mock", "--
        "--fail-source", "--json", "--help",
    },
    "curate_candidates.py": {
        "--input", "--hours", "--top", "--days", "--state-dir", "--
        "--include-today", "--taste-file", "--include", "--exclude"
        "--print-top", "--offset", "--json", "--help",
    },
    "audit_digest.py": {
        "--digest", "--candidates", "--extra-sources", "--min-items
        "--allow-outside-window", "--report", "--json", "--help",
    },
    "mark_published.py": {
        "--digest", "--candidates", "--extra-sources", "--state-dir
        "--hours", "--allow-outside-window", "--json", "--help",
        # 故意不放 "--force"：禁止 Agent 自己绕过审计闸写记忆！
    },
}




def _is_under(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False




# ── Function Calling 工具 schema（给模型看的「说明书」，descriptio


TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "read_skill",
            "description": "读取某个技能（skill）的正文或参考文档。
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "技能
                    "path": {"type": "string", "description": "要读
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_script",
            "description": (
                "运行当前技能 scripts/ 目录下的白名单 Python 脚本。
                "args 填脚本名后面的命令行参数组成的字符串数组（每
                "可运行脚本：fetch_feeds.py（采集）、curate_candida
                "返回脚本标准输出与退出码 returncode（0 通常表示成
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "script_name": {"type": "string", "description"
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "参数列表，如 [\"--input\", 
                        "default": [],
                    },
                },
                "required": ["script_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取文本文件内容。只允许读取 outputs/ 
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "把文本内容写入文件（UTF-8）。只允许写入两个位置：①
                "② 用户明确要求更新长期口味偏好时的 references/tast
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "目标
                    "content": {"type": "string", "description": "
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "网页搜索（DeepSeek Search 接口，按成功次数计费，需
                "① 免费信源粗筛后候选少于 8 条，需要补充近期 AI 新
                "结果会自动落盘到 outputs/web_extra_sources.json，
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜
                    "count": {"type": "integer", "description": "返
                },
                "required": ["query"],
            },
        },
    },
]




class ToolExecutor:
    """执行模型的工具调用。所有异常都在内部转成文本返回给模型，绝不


    def __init__(self, registry, skill_name: str = "daily_ai_digest
                 *, outputs_dir: Path | str | None = None, offline:
                 extra_script_args: dict[str, dict[str, str | None]
                 enabled_tools: set[str] | None = None):
        self.registry = registry
        self.skill_name = skill_name
        s = registry.get(skill_name)
        self.skill_dir: Path = s["dir"] if s else (registry.skills_
        self.scripts_dir = (self.skill_dir / "scripts").resolve()
        # 运行时产物目录：默认固定在作业根目录下的 outputs（与启动
        self.outputs_dir = Path(outputs_dir).resolve() if outputs_d
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        # 宿主附加参数：{脚本名: {flag: 值或 None}}。
        # 默认把 fetch / curate 的输出目录统一到 self.outputs_dir（
        # 避免「脚本写去 cwd/outputs、而 read_file 只放行自定义 out
        default_out_args = {
            "fetch_feeds.py": {"--out-dir": str(self.outputs_dir)},
            "curate_candidates.py": {"--out-dir": str(self.outputs_
        }
        for k, v in (extra_script_args or {}).items():
            default_out_args.setdefault(k, {}).update(v)
        self.extra_script_args = default_out_args


        # 当前会话实际开启的工具集合（执行层硬校验）：不能只在 tool
        self.enabled_tools: set[str] = set(enabled_tools) if enable
            sp["function"]["name"] for sp in TOOL_SPECS
        }
        self.extra_sources_path = (self.outputs_dir / "web_extra_so


        # 记录执行痕迹，方便最后落盘轨迹与自检断言
        self.calls: list[dict] = []


    def specs(self, *, enable_web_search: bool = True, include_read
        out = []
        for sp in TOOL_SPECS:
            name = sp["function"]["name"]
            if name == "web_search" and not enable_web_search:
                continue
            if name == "read_skill" and not include_read_skill:
                continue
            out.append(sp)
        return out


    def execute(self, name: str, args: dict) -> str:
        try:
            # 执行层权限闸：模型即使在文本里凭训练记忆叫出了 read_s
            # （只从 tools schema 里藏工具是不够的：模型读 system 
            if name not in self.enabled_tools:
                out = f"[工具未开启] 当前运行模式没有开启 {name} 工
                self.calls.append({"tool": name, "args": args, "out
                return out
            if name == "read_skill":
                out = self.registry.read_for_agent(str(args.get("na
            elif name == "run_script":
                out = self._run_script(args)
            elif name == "read_file":
                out = self._read_file(args)
            elif name == "write_file":
                out = self._write_file(args)
            elif name == "web_search":
                out = self._web_search(args)
            else:
                out = f"[错误] 未知工具 {name}。可用工具见工具列表
            self.calls.append({"tool": name, "args": args, "output_
            return out
        except Exception as e:
            msg = f"[工具异常] {name} 执行时发生未预期错误：{type(e
            self.calls.append({"tool": name, "args": args, "output_
            return msg


    # ── run_script ───────────────────────────────────────────────


    def _run_script(self, args: dict) -> str:
        script_name = str(args.get("script_name") or "").strip()
        script_args = args.get("args") or []
        # 离线模式下拒绝偷偷联网抓取（--mock 才能跑 fetch）：避免模
        if script_name not in ALLOWED_SCRIPTS or Path(script_name).
            return f"[run_script 拒绝] 只允许运行这 4 个脚本：{sort


        if not isinstance(script_args, list) or not all(isinstance(
            return "[run_script 参数错误] args 必须是字符串数组，例


        allowed_flags = ALLOWED_FLAGS[script_name]
        bad_flags = []
        for a in script_args:
            if "\x00" in a or len(a) > 500:
                return f"[run_script 拒绝] 存在非法参数（含空字符或
            if a.startswith("--"):
                flag_key = a.split("=", 1)[0]
                if flag_key not in allowed_flags:
                    bad_flags.append(flag_key)
        if bad_flags:
            extra = ""
            if "--force" in bad_flags and script_name == "mark_publ
                extra = "（特别说明：--force 用于人工跳过审计，禁止
            return f"[run_script 拒绝] {script_name} 不允许使用参数


        # 离线宿主模式：fetch_feeds.py 强制走本地样例（除非调用者自
        final_args = list(script_args)
        if self.offline and script_name == "fetch_feeds.py" and "--
            final_args.append("--mock")


        # 宿主注入的固定参数（如统一的已推库 --state-dir）：模型没
        inj = self.extra_script_args.get(script_name) or {}
        present_flags = {a.split("=", 1)[0] for a in final_args if 
        for flag, val in inj.items():
            if flag not in allowed_flags or flag in present_flags:
                continue
            final_args.append(flag)
            if val is not None:
                final_args.append(str(val))


        script_path = (self.scripts_dir / script_name).resolve()
        if not _is_under(script_path, self.scripts_dir) or not scri
            return f"[run_script 失败] 脚本文件不存在：{script_path


        try:
            proc = subprocess.run(
                [sys.executable, str(script_path), *final_args],
                cwd=str(Path.cwd()),          # 子进程工作目录固定
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=100,
                shell=False,                  # 关键：不经 shell，
            )
        except subprocess.TimeoutExpired:
            return f"[run_script 超时] {script_name} 运行超过 100 
        except Exception as e:
            return f"[run_script 失败] 无法启动子进程：{type(e).__n


        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        combined = stdout
        if stderr:
            combined += f"\n[stderr]\n{stderr}"


        # 截断上限给到 12000 字符（足够完整装下一页 25 条紧凑候选）
        # 并给出分页建议，避免模型看到「缺了一块」的列表后自己发明
        max_chars = 12000
        if len(combined) > max_chars:
            combined = combined[:8500] + (
                f"\n\n[警告：输出共 {len(combined)} 字符，此处省略
                f"如果正在查看候选列表，请勿凭这段有缺口的输出写稿
            ) + combined[-2000:]


        status_note = ""
        if script_name == "audit_digest.py":
            status_note = "\n（提示：审计 PASS 才能调用 mark_publis
        return f"[run_script 完成] {script_name} returncode={proc.r


    # ── read_file / write_file ───────────────────────────────────


    def _resolve_user_path(self, raw_path: str, *, for_write: bool 
        """把模型给的文件路径解析成绝对路径（兼容常见写法，尽量映射


        支持的写法（以读取 `references/taste_profile.md` 为例）：
          - 绝对路径原样解析；
          - `outputs/xxx` 先映射到 self.outputs_dir，若不存在且默认
          - `references/xxx` 映射到技能目录下的 references/；
          - 裸文件名（如 `digest_2026-12-24.md`）：写操作时落到 sel
        最终是否允许读/写，由调用处再用「是否位于允许根目录内」统一
        """
        s = raw_path.strip()
        p = Path(s)
        if p.is_absolute():
            return p.resolve()


        parts = p.parts
        if parts and parts[0].lower() == "outputs":
            rest = parts[1:]
            t1 = self.outputs_dir.joinpath(*rest).resolve()
            if for_write or t1.exists():
                return t1
            t2 = (PROJECT_ROOT / "outputs").joinpath(*rest).resolve
            if t2.exists():
                return t2
            return t1


        if parts and parts[0].lower() in ("references", "data"):
            return (self.skill_dir / p).resolve()


        # 裸文件名或普通相对路径：先看当前工作目录与项目根下是否已
        for base in ([Path.cwd(), PROJECT_ROOT] if not for_write el
            cand = (base / p).resolve()
            if cand.exists():
                return cand


        # 兜底：读/写都优先对齐到当前会话的 outputs_dir
        return (self.outputs_dir / p).resolve()


    def _allowed_read_roots(self) -> list[Path]:
        roots = [self.outputs_dir, (PROJECT_ROOT / "outputs").resol
        for sub in ("references", "data"):
            p = (self.skill_dir / sub).resolve()
            if p.is_dir():
                roots.append(p)
        # 去重保序
        out: list[Path] = []
        for r in roots:
            if r not in out:
                out.append(r)
        return out


    def _readable_files_hint(self) -> list[str]:
        """列出当前可读的现有文件绝对路径（最多 12 个），给找不到文
        paths: list[Path] = []
        refs_dir = (self.skill_dir / "references").resolve()
        if refs_dir.is_dir():
            paths.extend(sorted(refs_dir.glob("*.md")))
        for d in (self.outputs_dir, (PROJECT_ROOT / "outputs").reso
            if d.is_dir():
                paths.extend(sorted(d.glob("candidates_*.json"), ke
                paths.extend(sorted(d.glob("digest_*.md"), key=lamb
        out: list[str] = []
        for p in paths:
            s = str(p)
            if s not in out:
                out.append(s)
        return out[:12]


    def _read_file(self, args: dict) -> str:
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return "[read_file 失败] path 不能为空。"
        cand = self._resolve_user_path(raw_path, for_write=False)
        roots = self._allowed_read_roots()
        if not any(_is_under(cand, r) for r in roots):
            return f"[read_file 拒绝] 路径 {cand} 不在允许读取的目
        if not cand.is_file():
            return (f"[read_file 未找到] 文件不存在：{cand}。\n"
                    f"请直接使用下面已有的绝对路径之一（不要自己猜
        text = cand.read_text(encoding="utf-8", errors="replace")
        max_chars = 40000
        if len(text) > max_chars:
            text = text[:max_chars] + (f"\n...（文件共 {len(text)} 
                                       "如果这是候选池 JSON 且你想
        return f"【文件内容：{cand}】\n{text}"


    def _write_file(self, args: dict) -> str:
        raw_path = str(args.get("path") or "").strip()
        content = args.get("content")
        if not raw_path or not isinstance(content, str):
            return "[write_file 失败] 需要非空 path 和字符串 conten
        target = self._resolve_user_path(raw_path, for_write=True)
        # 口味档案也允许模型写相对路径 `references/taste_profile.md
        if raw_path.strip().replace("\\", "/").endswith("taste_prof
            target = (self.skill_dir / "references" / "taste_profil


        taste_target = (self.skill_dir / "references" / "taste_prof
        is_taste_update = (target == taste_target)


        if not is_taste_update:
            if not _is_under(target, self.outputs_dir):
                return (f"[write_file 拒绝] 只允许写入 outputs/ 目
                        f"你给的是 {target}。请把 path 改成 outputs
            if target.suffix.lower() not in (".md", ".json"):
                return f"[write_file 拒绝] outputs/ 下只允许写 .md 


        # 写口味档案前：先备份原文件，写完立刻用 load_taste 试解析
        # 为什么这么做：模型改 JSON 偶尔多打一个逗号，如果不校验就
        # 用户以为「改了口味没效果」——在写入当下就验证并回滚，问题
        backup_text = target.read_text(encoding="utf-8") if (is_tas
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(target)
        except Exception as e:
            return f"[write_file 失败] 写文件出错：{type(e).__name_


        if is_taste_update:
            import sys as _sys
            scripts_dir_str = str(self.scripts_dir)
            if scripts_dir_str not in _sys.path:
                _sys.path.insert(0, scripts_dir_str)
            from digest_utils import load_taste
            _, warnings = load_taste(target)
            if warnings:
                # 解析失败 → 回滚到备份
                if backup_text is not None:
                    tmp = target.with_suffix(target.suffix + ".tmp"
                    tmp.write_text(backup_text, encoding="utf-8")
                    tmp.replace(target)
                return (
                    f"[write_file 已回滚] 你写入的 taste_profile.md
                    "系统已自动恢复为原来的口味文件。请修正 JSON 语
                )
            return f"[write_file 成功] 已更新长期口味档案：{target}


        return f"[write_file 成功] 已写入 {target}（{len(content)} 


    # ── web_search（可选补充源，需要 Key） ───────────────────────


    def _web_search(self, args: dict) -> str:
        query = str(args.get("query") or "").strip()
        if not query or len(query) > 128:
            return "[web_search 参数错误] query 不能为空且长度不超
        count = max(1, min(int(args.get("count") or 5), 10))
        api_key = (os.getenv("DEEPSEEK_SEARCH_API_KEY") or os.geten
        if not api_key:
            return "[web_search 不可用] 未设置 DEEPSEEK_API_KEY（或
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deep
        try:
            resp = requests.post(
                f"{base_url}/v1/tools/search",
                headers={"Authorization": f"Bearer {api_key}", "Con
                json={"query": query, "count": count, "need_content
                timeout=25,
            )
        except requests.exceptions.SSLError as e:
            return f"[web_search 失败] TLS 证书校验失败（公司/学校
        except Exception as e:
            return f"[web_search 失败] 网络错误：{type(e).__name__}
        if resp.status_code != 200:
            return f"[web_search 失败] HTTP {resp.status_code}：{re


        data = resp.json()
        rows = data.get("results") or []
        if not rows:
            return f"[web_search 无结果] 「{query}」没有搜到结果。


        # 合并落盘到 outputs/web_extra_sources.json（按归一化 URL 
        existing: dict[str, dict] = {}
        if self.extra_sources_path.exists():
            try:
                old = json.loads(self.extra_sources_path.read_text(
                for it in (old.get("items") or []):
                    if it.get("url"):
                        from urllib.parse import urlsplit
                        sp = urlsplit(it["url"])
                        nk = (sp.netloc.lower() + sp.path.rstrip("/
                        existing[nk] = it
            except Exception:
                pass


        lines = [f"web_search「{query}」返回 {len(rows)} 条（已追加
        for i, r in enumerate(rows, 1):
            url = (r.get("url") or "").strip()
            if not url:
                continue
            title = (r.get("title") or "").strip()
            summary = (r.get("summary") or r.get("snippet") or "").
            date_s = r.get("date") or ""
            from urllib.parse import urlsplit
            sp = urlsplit(url)
            nk = (sp.netloc.lower() + sp.path.rstrip("/")).lower()
            existing[nk] = {
                "title": title, "url": url, "summary": summary[:800
                "site": r.get("site_name") or "", "from_query": que
            }
            meta_s = " —— ".join(x for x in [(r.get("site_name") or
            lines.append(f"\n[{i}] {title}" + (f"（{meta_s}）" if m
            lines.append(f"    URL: {url}")
            lines.append(f"    摘要: {summary[:600]}")


        _atomic_write_json(self.extra_sources_path, {"items": list(
        lines.append("\n注意：以上摘要来自搜索引擎，若要把其中条目
        return "\n".join(lines)

