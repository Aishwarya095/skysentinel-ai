"""SkySentinel AI dashboard. Presentation only; logic lives in the skysentinel package."""
import json
import os
import tempfile
from contextlib import nullcontext
from datetime import datetime, time
from pathlib import Path

import streamlit as st

from skysentinel import config, pipeline, runners
from skysentinel.agent import agent
from skysentinel.agent.tools import Tools
from skysentinel.ingest.video import VideoError, save_upload, validate_upload
from skysentinel.storage.repository import Repository
from skysentinel.telemetry import airlock
from skysentinel.vision.describer import Describer
from ui import views

st.set_page_config(page_title="SkySentinel AI · Security operations", page_icon="🛰️", layout="wide")


def secret(name):
    try:
        return st.secrets.get(name) or os.getenv(name)
    except FileNotFoundError:
        return os.getenv(name)


def active_gemini_key() -> str | None:
    raw = st.session_state.get("key") or secret("GEMINI_API_KEY") or ""
    cleaned = str(raw).strip()
    return cleaned or None


def max_upload_mb() -> int:
    try:
        val = st.get_option("server.maxUploadSize")
        return int(val) if val else 500
    except Exception:
        return 500


def media_root() -> Path:
    root = Path(os.getenv("SKYSENTINEL_MEDIA_DIR", "data/processed"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def new_session():
    st.session_state.dir = tempfile.TemporaryDirectory()
    zones = config.load()["zones"]
    st.session_state.applied_zone_config = zones
    st.session_state.zone_geometry_editor = json.dumps(zones, indent=2)
    st.session_state.zone_editor_message = "Default project zones loaded."
    media = media_root()
    db_path = Path(os.getenv("SKYSENTINEL_DB_PATH", str(media / "sentinel.db")))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    st.session_state.media_root = media
    st.session_state.repo = Repository(str(db_path))
    st.session_state.videos_by_run = {}
    st.session_state.chats_by_run = {}
    st.session_state.context_by_run = {}
    st.session_state.vlm_errors_by_run = {}
    st.session_state.vlm_error_details_by_run = {}


def process(**kw):
    cfg = config.load({
        "rules.loitering.seconds": st.session_state.get("loiter", 30),
        "zones": st.session_state.get("applied_zone_config", config.load()["zones"]),
    })
    images = st.session_state.media_root / "frames" / f"run{datetime.now():%H%M%S%f}"
    clock = st.session_state.get("clock", time(23, 30)).strftime("%H:%M:%S")
    if kw.get("airlock"):
        key = active_gemini_key()
        describer = Describer(key, cfg["settings"]["vlm"]["model"]) if key else None
        limit = float(kw.get("max_seconds") or cfg["settings"]["video"]["max_seconds"])
        bar = st.progress(0.0, "Processing AirLock+ UAV flight…")
        try:
            run = runners.run_airlock(
                st.session_state.repo,
                cfg,
                image_dir=images,
                describer=describer,
                max_seconds=limit,
                progress=lambda t: bar.progress(min(t / limit, 1.0), f"Processed {t:.0f} / {limit:.0f} s"),
            )
        finally:
            bar.empty()
        st.session_state.videos_by_run[run] = str(airlock.sequence_paths()["video"])
        st.session_state.vlm_errors_by_run[run] = describer.errors if describer else 0
        st.session_state.vlm_error_details_by_run[run] = describer.last_error if describer else None
    elif "video" not in kw:
        run = runners.run_scenario(st.session_state.repo, cfg, images, clock)
        st.session_state.videos_by_run[run] = None
        st.session_state.vlm_errors_by_run[run] = 0
        st.session_state.vlm_error_details_by_run[run] = None
    else:
        key = active_gemini_key()
        describer = Describer(key, cfg["settings"]["vlm"]["model"]) if key else None
        bar = st.progress(0.0, "Detecting and tracking…")
        limit = cfg["settings"]["video"]["max_seconds"]
        try:
            run = runners.run_video(st.session_state.repo, cfg, kw["video"], images, clock, describer,
                                    progress=lambda t: bar.progress(min(t / limit, 1.0), f"Processed {t:.0f} s"))
        finally:
            bar.empty()
        st.session_state.videos_by_run[run] = kw["video"]
        st.session_state.vlm_errors_by_run[run] = describer.errors if describer else 0
        st.session_state.vlm_error_details_by_run[run] = describer.last_error if describer else None
    st.session_state.run = run
    st.session_state.chats_by_run.setdefault(run, [])
    st.session_state.context_by_run.setdefault(run, {})
    run_info = st.session_state.repo.get_run(run)
    run_cfg = json.loads(run_info["config_json"]) if run_info else cfg
    tools = Tools(st.session_state.repo, run, pipeline.local_tz(run_cfg))
    with getattr(st.session_state.repo, "lock", nullcontext()):
        if not st.session_state.repo.rows("SELECT 1 FROM summaries WHERE run_id=? LIMIT 1", (run,)):
            st.session_state.repo.insert("summaries", run_id=run, text=tools.summarize(), generator="template",
                                         created_at=datetime.now().astimezone().isoformat())
            st.session_state.repo.db.commit()


if "repo" not in st.session_state:
    new_session()
    process()

with st.sidebar:
    st.title("SkySentinel AI", icon=":material/satellite_alt:")
    st.caption("Drone security operations · Local-first analyst")
    runs = st.session_state.repo.list_runs()
    if runs:
        run_ids = [r["run_id"] for r in runs]
        by_id = {r["run_id"]: r for r in runs}
        if st.session_state.get("run") not in by_id:
            st.session_state.run = run_ids[0]
        st.session_state["active_run_selector"] = st.session_state.run
        st.selectbox(
            "Active processing run",
            options=run_ids,
            key="active_run_selector",
            on_change=lambda: st.session_state.update(run=st.session_state.active_run_selector),
            format_func=lambda rid: (
                f"Run #{rid} · {'REAL' if by_id[rid]['run_type'] == 'real' else 'SIMULATED'} · "
                f"{by_id[rid]['video']}"
            ),
        )
    st.subheader("Run controls", icon=":material/tune:")
    st.time_input("Simulated clock at video start", time(23, 30), key="clock",
                  help="Night rules use this clock, not the lighting in the video.")
    st.slider("Loitering threshold (seconds)", 5, 90, 30, key="loiter")
    with st.expander("Security zones · applies to future runs"):
        st.caption("Edit normalized 0–1 polygon coordinates and the gate line as JSON. Each new run stores its own geometry snapshot.")
        st.text_area("Zone and gate geometry JSON", key="zone_geometry_editor", height=230)
        if st.button("Apply zone geometry", key="apply-zone-geometry"):
            try:
                candidate = json.loads(st.session_state.zone_geometry_editor)
                st.session_state.applied_zone_config = config.validate_zone_config(candidate)
                st.session_state.zone_editor_message = "Validated and applied to future processing runs."
            except (ValueError, TypeError) as exc:
                st.session_state.zone_editor_message = f"Not applied: {exc}"
        message = st.session_state.get("zone_editor_message", "")
        if message.startswith("Not applied:"):
            st.error(message)
        else:
            st.caption(message)
    if st.button("Run simulated scenario", type="primary", icon=":material/play_arrow:", width="stretch"):
        process()
    st.divider()
    st.subheader("Video analysis", icon=":material/video_camera_front:")
    limit_mb = max_upload_mb()
    upload = st.file_uploader("Analyse your own clip", type=["mp4", "avi", "mov"], key="clip_upload",
                              help=f"Fixed or hovering camera. Max {limit_mb} MB · MP4, AVI, MOV.")
    valid_upload, upload_error = validate_upload(upload, limit_mb)
    if upload_error:
        st.error(upload_error)
    elif valid_upload:
        size_mb = (getattr(upload, "size", None) or len(upload.getvalue())) / (1024 * 1024)
        st.caption(f"Ready: {upload.name} ({size_mb:.2f} MB)")
    else:
        st.caption(f"Max {limit_mb} MB · MP4, AVI, MOV")
    st.text_input("Gemini API key (optional)", type="password", key="key",
                  help="Adds frame descriptions and smarter question routing.")
    if active_gemini_key():
        st.caption(f"Gemini active (`{config.load()['settings']['vlm']['model']}`) · frame descriptions & routing enabled.")
    if st.button("Analyse clip", key="analyse_clip", disabled=not valid_upload, width="stretch"):
        path = save_upload(upload, Path(st.session_state.dir.name))
        analysed = False
        try:
            process(video=path)
            analysed = True
        except VideoError:
            st.error("That file could not be read as a video.")
        except Exception as e:  # model download, memory or decoder failure
            st.error(f"Processing failed: {type(e).__name__}: {e}")
        if analysed:
            st.rerun()
    al_paths = airlock.sequence_paths()
    al_ready = al_paths["video"].exists() and al_paths["telemetry"].exists()
    if al_ready:
        st.divider()
        st.subheader("AirLock+ UAV dataset", icon=":material/flight_takeoff:")
        al_durations = {"30 s (quick demo)": 30.0, "90 s (default)": 90.0, "Full flight (238.4 s)": 240.0}
        al_choice = st.selectbox("DJI_1005 processing window", list(al_durations), index=1, key="airlock_duration_label")
        st.caption("Ready: `DJI_1005_1080p.mp4` + synchronized GPS CSV (`data/airlock/`).")
        if st.button("Run AirLock+ DJI_1005", key="run_airlock", width="stretch"):
            try:
                process(airlock=True, max_seconds=al_durations[al_choice])
                st.rerun()
            except Exception as e:
                st.error(f"AirLock+ processing failed: {type(e).__name__}: {e}")
    source = secret("SOURCE_URL")
    st.divider()
    st.caption("Licensed AGPL-3.0 · Ultralytics YOLO" + (f" · [Source code]({source})" if source else ""))

repo, run = st.session_state.repo, st.session_state.run
info = repo.get_run(run)
cfg = json.loads(info["config_json"])
tools = Tools(repo, run, pipeline.local_tz(cfg))
run_video_path = st.session_state.videos_by_run.get(run)
if not run_video_path and info.get("telemetry_provenance") == "airlock_uav_telemetry":
    candidate = airlock.sequence_paths()["video"]
    if candidate.exists():
        run_video_path = str(candidate)
chat_history = st.session_state.chats_by_run.setdefault(run, [])
run_context = st.session_state.context_by_run.setdefault(run, {})

st.title("Security operations", icon=":material/radar:")
st.caption(f"Run #{run} · {info['video']}")
if info["run_type"] == "simulated":
    st.warning(
        f"**ACTIVE RUN: SIMULATED** · Scenario: `{info['video']}` · Run ID: `{run}` · "
        f"Telemetry: `Simulated` (scripted detections, no real footage)",
        icon=":material/science:",
    )
elif info.get("telemetry_provenance") == "airlock_uav_telemetry":
    src_dur = info.get("source_duration_s")
    proc_dur = info.get("duration_s")
    dur_note = (
        f" · Processed `{proc_dur:.1f} s` of `{src_dur:.1f} s` flight"
        if src_dur and proc_dur and src_dur - proc_dur > 0.5
        else ""
    )
    st.info(
        f"**ACTIVE RUN: REAL VIDEO · Real AirLock+ UAV footage and telemetry** · "
        f"Video: `{info['video']}` · Run ID: `{run}` · Detector: `{info['model']} + {info['tracker']}`{dur_note}",
        icon=":material/flight:",
    )
else:
    st.info(
        f"**ACTIVE RUN: REAL VIDEO** · Video: `{info['video']}` · Run ID: `{run}` · "
        f"Detector: `{info['model']} + {info['tracker']}` · Telemetry: `Simulated`",
        icon=":material/videocam:",
    )
if st.session_state.vlm_errors_by_run.get(run):
    detail = st.session_state.get("vlm_error_details_by_run", {}).get(run)
    detail_note = f" ({detail})" if detail else ""
    st.warning(
        f"{st.session_state.vlm_errors_by_run[run]} vision-model call(s) failed{detail_note}; "
        "detection and alerts are unaffected.",
        icon=":material/visibility_off:",
    )

views.render(repo, run, tools, info, cfg, video_path=run_video_path)

with st.container(border=True):
    st.subheader(f"Ask the analyst · Run #{run}", icon=":material/psychology:")
    st.caption("Show all tracked cars with their tracker IDs · How many vehicle detections are recorded? · "
               "Was anyone loitering? · What do you recommend? · Summarize the current video")
    with st.form(f"ask_{run}", clear_on_submit=True):
        q = st.text_input("Question", max_chars=300, key=f"q_{run}")
        if st.form_submit_button("Ask") and q.strip():
            key = active_gemini_key()
            router = Describer(key, cfg["settings"]["vlm"]["model"]) if key else None
            chat_history.insert(0, (q, agent.answer(tools, q, router, context=run_context)))
    for q, a in chat_history:
        st.chat_message("user").text(q)
        st.chat_message("assistant").markdown(a)
