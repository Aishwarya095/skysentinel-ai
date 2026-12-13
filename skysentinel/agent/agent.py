"""Question -> one tool call -> answer written from the returned rows.

Deterministic offline routing handles all core database queries without an LLM.
The language model (optional) only chooses the tool and its arguments; the answer text
is always composed strictly from the active processing run's database records."""
import re

RULES = {
    "loiter": "loitering",
    "restricted": "restricted_vehicle",
    "repeat": "repeat_visit",
    "night": "night_presence",
    "entry": "entry",
    "exit": "exit",
    "left": "exit",
}
OBJECTS = {
    "person": "person",
    "persons": "person",
    "people": "person",
    "car": "car",
    "cars": "car",
    "truck": "truck",
    "trucks": "truck",
    "bus": "bus",
    "buses": "bus",
    "motorcycle": "motorcycle",
    "motorcycles": "motorcycle",
    "bicycle": "bicycle",
    "bicycles": "bicycle",
    "bike": "bicycle",
    "bikes": "bicycle",
    "vehicle": "vehicle",
    "vehicles": "vehicle",
}
COLOURS = ["black", "white", "grey", "red", "orange", "yellow", "green", "blue", "purple"]
TOOLS = [
    "summarize",
    "summarize_video",
    "get_processing_run_summary",
    "objects",
    "get_tracks",
    "get_track_history",
    "get_first_observation",
    "count_detections",
    "count_object_observations",
    "get_alerts",
    "get_events",
    "get_event_frames",
    "count_visits",
    "search_frames",
    "get_frame_details",
    "get_telemetry",
    "get_missing_telemetry_frames",
    "get_recommendations",
]
ALLOWED_ARG_KEYS = (
    "severity", "rule", "object", "colour", "start", "end", "at", "frame_id", "event_id",
    "tracker_id", "timestamp", "start_at", "end_at", "sort_by", "limit", "offset",
)
ROUTER_PROMPT = """Choose one tool for the question. Return JSON {"tool": ..., "args": {...}}.
summarize(); summarize_video(start, end); get_processing_run_summary(); objects();
get_tracks(object, colour, start, end, sort_by: duration, limit);
get_track_history(tracker_id); get_first_observation(object, colour, start, end);
count_object_observations(object, colour, start, end); get_alerts(severity, start, end, rule, status);
get_events(rule: loitering|restricted_vehicle|repeat_visit|entry|exit|night_presence, object, start, end);
get_event_frames(event_id); count_visits(object, colour); search_frames(object, colour, start, end, frame_id, tracker_id);
get_frame_details(frame_id); get_telemetry(start, end, at); get_missing_telemetry_frames(limit); get_recommendations().
object: person|car|truck|bus|motorcycle|bicycle|vehicle. start/end/at: 24 h HH:MM. Omit unknown arguments.
Question: """

_NEGATIVE_CLAUSE = re.compile(r"\b(?:do not|don't|never|without)\b[^.?!]*")


def _times(q: str):
    found = re.findall(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", q)
    out = []
    for h, m, ap in found[:2]:
        h = int(h) % 12 + (12 if ap == "pm" else 0) if ap else int(h)
        out.append(f"{h % 24:02}:{m or '00'}")
    return (out[0], out[1]) if len(out) == 2 else (None, None)


def _strip_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


def route(question: str, context: dict | None = None):
    q = question.lower().strip()
    clean_q = _NEGATIVE_CLAUSE.sub(" ", q)
    words = re.findall(r"[a-z]+", clean_q)
    obj = next((OBJECTS[w] for w in words if w in OBJECTS), None)
    colour = next((w for w in words if w in COLOURS), None)

    has_window = bool(re.search(r"\b(between|from)\b", clean_q) or re.search(r"\b\d{1,2}:\d{2}\b", clean_q))
    start, end = _times(clean_q) if has_window else (None, None)
    window = {"start": start, "end": end} if start and end else {}

    frame_match = re.search(r"\bframe\s*(?:id\s*)?#?(\d+)\b", clean_q)
    frame_id = int(frame_match.group(1)) if frame_match else None
    event_match = re.search(r"\bevent\s*(?:id\s*)?#?(\d+)\b", clean_q)
    event_id = int(event_match.group(1)) if event_match else None
    tracker_match = re.search(r"\b(?:tracker|track)(?:\s+id)?\s*#?(\d+)\b", clean_q)
    tracker_id = int(tracker_match.group(1)) if tracker_match else None

    if re.search(r"\b(recommend\w*|suggest\w*|advise|next step|next action|what should|what to do)\b", clean_q):
        return "get_recommendations", {}

    if re.search(r"\b(processing run|run details|run metadata|run summary)\b", clean_q):
        return "get_processing_run_summary", {}

    if "surveillance activity" in clean_q or (
        re.search(r"\b(summar\w*|overview)\b", clean_q)
        and not re.search(r"\b(object|objects|track|tracks|tracked|tracker|vehicle|vehicles|video|flight|gap|gaps|camera|motion|limitation|limitations)\b", clean_q)
    ):
        return "summarize", {}

    if re.search(r"\b(summar\w*|overview)\b", clean_q) or "what happened during this video" in clean_q:
        if re.search(r"\b(processing run|run details|run metadata|run summary)\b", clean_q):
            return "get_processing_run_summary", {}
        return "summarize_video", {}

    if re.search(r"\bmissing\b", clean_q) and re.search(r"\b(telemetry|gps)\b", clean_q):
        return "get_missing_telemetry_frames", {}

    if re.search(r"\b(telemetry|gps|altitude|heading|latitude|longitude|coordinates|provenance|position)\b", clean_q):
        if window:
            return "get_telemetry", window
        single = re.search(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)?\b", clean_q)
        if single:
            h, m, s, ap = single.group(1), single.group(2), single.group(3), single.group(4)
            hi = int(h) % 12 + (12 if ap == "pm" else 0) if ap else int(h)
            at_val = f"{hi % 24:02}:{m}" + (f":{s}" if s else "")
            return "get_telemetry", {"at": at_val}
        return "get_telemetry", {}

    if re.search(r"\b(camera|motion|stability|unstable|suppression|paused|zone monitoring)\b", clean_q):
        return "summarize_video", {}

    is_followup = bool(context) and bool(
        re.search(r"\b(which one|that track|that vehicle|this track|this vehicle|those|them|it)\b", clean_q)
    )
    if is_followup and obj is None:
        obj = context.get("object")
    if is_followup and colour is None:
        colour = context.get("colour")

    if tracker_id is None and is_followup:
        tracker_id = context.get("tracker_id")

    if (tracker_id is not None and not frame_match and not re.search(r"\bframes?\b", clean_q)
            and not re.search(r"\b(longest|shortest|lasted|duration)\b", clean_q)):
        return "get_track_history", {"tracker_id": tracker_id}

    if event_match and re.search(r"\b(evidence|frames?|support)\b", clean_q):
        return "get_event_frames", {"event_id": event_id}

    if frame_id is not None and re.search(r"\b(detail|details|retrieve|display|show|what is in|contents?)\b", clean_q):
        return "get_frame_details", {"frame_id": frame_id}

    if tracker_id is not None and re.search(
        r"\b(history|observations?|first|last|gap|gaps|zone|occupancy|events?|evidence|what did|where)\b", clean_q
    ):
        return "get_track_history", {"tracker_id": tracker_id}

    if is_followup and tracker_id is not None and re.search(
        r"\b(when|where|what|which|show|list|tell|explain|gaps?|events?|history|first|last)\b", clean_q
    ) and not re.search(r"\b(longest|shortest|lasted|duration)\b", clean_q):
        return "get_track_history", {"tracker_id": tracker_id}

    if (re.search(r"\b(first|earliest)\b", clean_q)
            and re.search(r"\b(observed|seen|detected|observation)\b", clean_q)
            and not (window and re.search(r"\b(between|from)\b", clean_q))):
        return "get_first_observation", _strip_none({"object": obj, "colour": colour, **window})

    if re.search(r"\b(restricted|loiter|repeat visit|return visit|night presence)\b", clean_q):
        rule = "restricted_vehicle" if "restricted" in clean_q else (
            "loitering" if "loiter" in clean_q else (
                "repeat_visit" if re.search(r"\b(repeat|return)\b", clean_q) else "night_presence"
            )
        )
        return "get_events", _strip_none({"rule": rule, "object": obj, **window})

    if re.search(r"\b(longest|shortest|lasted|duration)\b", clean_q):
        return "get_tracks", _strip_none({"object": obj, "colour": colour, "sort_by": "duration", "limit": 1, **window})

    if re.search(r"how many times|\bvisit\b|how often", clean_q):
        return "count_visits", _strip_none({"object": obj, "colour": colour})

    if re.search(r"what (objects|was detected|did)|which objects|objects (were|detected)", clean_q):
        return "objects", {}

    if re.search(r"\b(alert|alerts|suspicious|incident)\b", clean_q):
        status = next((state for state in ("open", "acknowledged", "resolved")
                       if re.search(rf"\b{state}\b", clean_q)), None)
        severity = next((level for level in ("High", "Medium", "Low", "Review")
                         if re.search(rf"\b{level.lower()}\b", clean_q)), None)
        rule = next((rule for keyword, rule in RULES.items() if re.search(rf"\b{keyword}", clean_q)), None)
        return "get_alerts", {
            **window, **_strip_none({"status": status, "severity": severity, "rule": rule})
        }

    if re.search(r"\b(detection|detections|observation|observations|detected)\b", clean_q) and re.search(
        r"\b(how many|count|total|recorded|number|any|were|was|have|has)\b", clean_q
    ):
        return "count_object_observations", _strip_none({"object": obj, "colour": colour, **window})

    if is_followup and tracker_id is not None:
        return "get_track_history", {"tracker_id": tracker_id}

    if re.search(r"\b(enter|entered|cross|crossed|exit|exited|leave|left)\b", clean_q):
        rule = "exit" if re.search(r"\b(exit|exited|leave|left)\b", clean_q) else "entry"
        return "get_events", _strip_none({"rule": rule, "object": obj, **window})

    if event_id is not None:
        return "get_event_frames", {"event_id": event_id}

    if frame_id is not None or re.search(r"\bframes?\b", clean_q):
        return "search_frames", _strip_none({
            "object": obj, "colour": colour, "frame_id": frame_id, "tracker_id": tracker_id, **window
        })

    if (
        re.search(r"\b(track|tracks|tracked|tracker|unique|first seen|last seen|gap|gaps)\b", clean_q)
        or re.search(r"\blist\b", clean_q)
    ):
        return "get_tracks", _strip_none({"object": obj, "colour": colour, **window})

    for word, rule in RULES.items():
        if re.search(rf"\b{word}", clean_q):
            return "get_events", _strip_none({"rule": rule, "object": obj, **window})

    if "happen" in clean_q or "event" in clean_q:
        return "get_events", _strip_none({"object": obj, **window})

    if obj or colour or window:
        return "search_frames", _strip_none({"object": obj, "colour": colour, **window})

    return None, {}


def _normalize_model_args(raw_args: dict) -> dict:
    args = {}
    for k, v in raw_args.items():
        if k not in ALLOWED_ARG_KEYS or isinstance(v, bool) or not isinstance(v, (str, int)):
            continue
        if isinstance(v, str):
            v = v.strip()
            if not v:
                continue
        if k == "object" and isinstance(v, str):
            mapped = OBJECTS.get(v.lower())
            if not mapped:
                continue
            args[k] = mapped
        elif k == "colour" and isinstance(v, str):
            args[k] = v.lower()
        elif k == "severity" and isinstance(v, str):
            sev = v.title()
            if sev in {"Low", "Medium", "High", "Review"}:
                args[k] = sev
        elif k == "status" and isinstance(v, str):
            st_val = v.lower()
            if st_val in {"open", "acknowledged", "resolved"}:
                args[k] = st_val
        elif k in {"start", "end"} and isinstance(v, str) and re.match(r"^\d{2}:\d{2}(?::\d{2})?$", v):
            args[k] = v[:5]
        elif k in {"frame_id", "event_id", "tracker_id", "limit", "offset"}:
            try:
                args[k] = int(v)
            except ValueError:
                continue
        else:
            args[k] = v
    return args


def answer(tools, question: str, model=None, context: dict | None = None) -> str:
    """`model` is an optional Describer used only for routing. Answers are always built from DB tools."""
    name, args = None, {}
    is_followup = bool(context) and bool(
        re.search(r"\b(which one|that track|that vehicle|this track|this vehicle|those|them|it)\b", question.lower())
    )
    if model and model.key:
        try:
            ctx_note = ""
            if isinstance(context, dict) and context:
                ctx_parts = [f"{k}={context[k]}" for k in ("tracker_id", "object", "colour") if context.get(k) is not None]
                if ctx_parts:
                    ctx_note = f"\nActive follow-up context: {', '.join(ctx_parts)}"
            data = model.call([{"text": ROUTER_PROMPT + question[:400] + ctx_note}])
            if data.get("tool") in TOOLS:
                name = data["tool"]
                raw_args = data.get("args", {}) if isinstance(data.get("args"), dict) else {}
                args = _normalize_model_args(raw_args)
                if is_followup:
                    if name == "get_track_history" and "tracker_id" not in args and context.get("tracker_id") is not None:
                        args["tracker_id"] = context["tracker_id"]
                    if name in {"get_tracks", "get_first_observation", "count_object_observations", "search_frames"}:
                        if "object" not in args and context.get("object") is not None:
                            args["object"] = context["object"]
                        if "colour" not in args and context.get("colour") is not None:
                            args["colour"] = context["colour"]
        except Exception:        # quota, network or malformed output: use the offline router
            pass
    if not name:
        name, args = route(question, context=context)
    if not name:
        return (
            "I can answer about unique tracked objects, detection counts, frames, visits, "
            "loitering/events, alerts, telemetry provenance, and video summaries."
        )
    try:
        result = getattr(tools, name)(**args)
    except TypeError:
        # Optional model routing can produce unsupported parameters; retry with the deterministic router.
        name, args = route(question, context=context)
        if not name:
            return "I could not turn that into a database query."
        try:
            result = getattr(tools, name)(**args)
        except Exception as exc:
            return f"I could not retrieve a grounded answer from Run #{tools.run_id} ({type(exc).__name__})."
    except Exception as exc:
        return f"I could not retrieve a grounded answer from Run #{tools.run_id} ({type(exc).__name__})."

    if isinstance(context, dict):
        if not is_followup:
            context.clear()
        context.update({"tool": name})
        for key in ("object", "colour"):
            if args.get(key) is not None:
                context[key] = args[key]
        selected_tracker = args.get("tracker_id")
        if name == "get_first_observation" and result:
            selected_tracker = result["tracker_id"]
        elif name == "get_tracks" and result and (args.get("sort_by") == "duration" or len(result) == 1):
            selected_tracker = result[0]["tracker_id"]
        elif name == "get_track_history" and result:
            selected_tracker = result["tracker_id"]
        if selected_tracker is not None:
            context["tracker_id"] = selected_tracker
    return _write(tools, name, args, result, question)


def _format_tracks(args: dict, rows: list[dict], question: str) -> str:
    what = " ".join(v for v in (args.get("colour"), args.get("object")) if v)
    scope = f" first seen between {args['start']} and {args['end']}" if args.get("start") and args.get("end") else ""
    if not rows:
        return "No matching tracks were found in the selected processing run."
    if args.get("sort_by") == "duration" and len(rows) == 1:
        r = rows[0]
        label = f"{r['colour']} {r['class_name']}" if r.get("colour") else r["class_name"]
        return (
            f"Track #{r['tracker_id']} ({label}) lasted the longest at {r['duration_s']:.1f} s "
            f"(first seen {r['first_seen_clock']}, last seen {r['last_seen_clock']}, "
            f"{r['observation_count']} detections across {len(r['frame_ids'])} frame(s); "
            f"Run #{args.get('_run_id', '') or 'active'}).\n\n"
            + _tracks_table(rows)
        )
    q_low = question.lower()
    header = (
        f"Found {len(rows)} unique {what + ' ' if what else ''}track(s){scope}:\n\n"
        if "how many" in q_low or "unique" in q_low
        else f"{len(rows)} unique {what + ' ' if what else ''}track(s){scope}:\n\n"
    )
    gapped = [r for r in rows if r["gap_count"] > 0]
    gap_note = (
        f"\n\nTracking gaps (inferred from missing sampled frames; no separate gap table is stored): "
        + ", ".join(f"Track #{r['tracker_id']} ({r['gap_count']} gap(s), max {r['max_gap_s']:.1f} s)" for r in gapped)
        + "."
        if gapped
        else "\n\nTrack-gap records: no separate gap table is stored; no multi-frame sampling gaps observed among these tracks."
    )
    return header + _tracks_table(rows) + gap_note


def _tracks_table(rows: list[dict]) -> str:
    lines = [
        "| Tracker ID | Class | Colour | First seen | Last seen | Duration (s) | Detections | Supporting frames |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        fids = ", ".join(map(str, r["frame_ids"][:6])) + ("…" if len(r["frame_ids"]) > 6 else "")
        lines.append(
            f"| {r['tracker_id']} | {r['class_name']} | {r['colour'] or '—'} | "
            f"{r['first_seen_clock']} | {r['last_seen_clock']} | {r['duration_s']:.1f} | "
            f"{r['observation_count']} | {fids} |"
        )
    return "\n".join(lines)


def _format_summarize_video(data: dict) -> str:
    if not data["total_frames"]:
        if data.get("status") == "failed":
            return f"Run #{data['run_id']} failed before any frames were recorded; no video observations are available."
        return f"No frames were recorded in Run #{data['run_id']}; video observations are unavailable."
    lines = [
        f"From {data['start_clock']} to {data['end_clock']} (Run #{data['run_id']}, "
        f"{str(data['run_type']).upper()}, `{data['video']}`): "
        f"{data['counts']['unique_tracks']} unique track(s), "
        f"{data['counts']['total_detections']} detection observation(s) across "
        f"{data['counts']['unique_frames']}/{data['total_frames']} sampled frame(s)."
    ]
    if data["tracks"]:
        lines.append("\n**Tracked objects:**\n" + _tracks_table(data["tracks"]))
        gapped = [r for r in data["tracks"] if r["gap_count"] > 0]
        if gapped:
            lines.append(
                "\n**Tracking gaps (derived from sampled frame timestamps):** "
                + "; ".join(f"#{r['tracker_id']} ({r['class_name']}): {r['gap_count']} gap(s), max {r['max_gap_s']:.1f} s" for r in gapped)
            )
        else:
            lines.append("\n**Tracking gaps:** No separate gap-event table is recorded; no sampling gaps detected across tracked objects.")
    else:
        lines.append("\n**Tracked objects:** No matching tracks recorded.")

    if data["unstable_frames"] > 0:
        shift_note = (
            f" (max shift {data['max_camera_shift']:.1%} of frame width)"
            if data["max_camera_shift"] is not None
            else ""
        )
        lines.append(
            f"\n**Camera-motion limitation:** Camera movement was detected in {data['unstable_frames']} of "
            f"{data['total_frames']} sampled frame(s){shift_note}. Static image-space zone rules were paused there."
        )
    else:
        lines.append(
            f"\n**Camera-motion status:** Stable in all {data['total_frames']} sampled frame(s)."
        )

    prov_label = (
        "Real AirLock+ UAV telemetry (`airlock_uav_telemetry`; object GPS unavailable without camera pose)"
        if data["telemetry_provenance"] == "airlock_uav_telemetry"
        else f"`{data['telemetry_provenance']}` ({data['telemetry_samples']} sample(s); simulated hovering-drone telemetry)"
    )
    lines.append(
        f"\n**Telemetry provenance:** {prov_label} · {data['telemetry_samples']} sample(s)."
    )
    if data["events"]:
        lines.append(
            "\n**Recorded events:**\n"
            + "\n".join(
                f"- {e['start_time']} · {e['rule_id'].replace('_', ' ')} ({e['certainty']}, "
                f"{e['severity']}, Track #{e['tracker_id'] if e['tracker_id'] is not None else '—'}): "
                f"{e['reason']} · frame IDs {e.get('evidence_frame_ids') or '—'}"
                for e in data["events"]
            )
        )
    else:
        lines.append("\n**Recorded events:** None recorded in this run.")
    if data["alerts"]:
        lines.append(
            "\n**Alerts:**\n" + "\n".join(
                f"- Alert #{a['id']} [{a['severity']}, {a['status']}] at {a['start_time']}: {a['message']} "
                f"(evidence frame IDs {a.get('evidence_frames') or '—'})"
                for a in data["alerts"]
            )
        )
    else:
        lines.append("\n**Alerts:** None recorded in this run.")
    return "\n".join(lines)


def _format_track_history(tools, history: dict) -> str:
    if not history:
        return "No matching tracker ID was found in the selected processing run."
    label = f"{history['colour']} {history['class']}" if history.get("colour") else history["class"]
    lines = [
        f"Track #{history['tracker_id']} ({label}) in Run #{history['run_id']} was first observed at "
        f"{history['first_seen']} and last observed at {history['last_seen']} "
        f"({history['observation_count']} observation(s), {history['observed_duration_s']:.2f} s observed span; "
        f"tracker IDs are per-run labels, not persistent identities).",
        f"Last normalized bounding box: {history['last_bbox'] or 'unavailable'}.",
        f"Observed zone occupancy: " + (
            "; ".join(
                f"{zone['zone']} at {zone['first_observed_at']} through {zone['last_observed_at']} "
                f"(sampled frames {zone['frame_ids']})" for zone in history["zone_occupancy"]
            ) or "none recorded from sampled detections"
        ) + ".",
    ]
    if history["tracking_gaps"]:
        lines.append(
            "Tracking gaps inferred from sampled observations: " + "; ".join(
                f"{gap['from_time']} to {gap['to_time']} ({gap['gap_s']:.2f} s; "
                f"frames {gap['from_frame_id']}–{gap['to_frame_id']})"
                for gap in history["tracking_gaps"]
            ) + f"; configured tolerance {history['gap_tolerance_s']:.2f} s."
        )
    else:
        lines.append(
            f"No sampled-observation gap exceeded the configured {history['gap_tolerance_s']:.2f} s tolerance."
        )
    if history["events"]:
        lines.append(
            "Associated recorded events: " + "; ".join(
                f"event #{event['event_id']} {event['rule_id']} at {event['start_time']} "
                f"(evidence frames {sorted({row['frame_id'] for row in event['evidence_frames']}) or '—'})"
                for event in history["events"]
            ) + "."
        )
    else:
        lines.append("No events were associated with this track in the selected run.")
    return "\n".join(lines)


def _format_run_summary(data: dict) -> str:
    if not data:
        return "No processing run is available."
    details = [
        f"Run #{data['run_id']} ({str(data['run_type'] or 'unknown').upper()}) status: {data.get('status') or 'unknown'}.",
        f"Source video: `{data.get('video') or 'unavailable'}`; model: `{data.get('model') or 'unavailable'}`; "
        f"tracker: `{data.get('tracker') or 'unavailable'}`.",
    ]
    if data["total_frames"]:
        details.append(
            f"Recorded {data['counts']['total_detections']} detection observation(s) across "
            f"{data['counts']['unique_frames']} indexed frame(s), {data['counts']['unique_tracks']} unique track(s), "
            f"from {data['start_time']} to {data['end_time']}."
        )
    else:
        details.append("No frames were recorded for this run.")
    details.append(
        f"Recorded events: {len(data['events'])}; alerts: {len(data['alerts'])}; "
        f"telemetry: `{data['telemetry_provenance']}` ({data['telemetry_samples']} sample(s)); "
        f"sync quality: {data['telemetry_sync_quality'] or 'unavailable'}."
    )
    if data["unstable_frames"]:
        details.append(
            f"Camera stability was flagged in {data['unstable_frames']} of {data['total_frames']} indexed frames; "
            "static image-space zone rules were suppressed on flagged frames."
        )
    return "\n".join(details)


def _write(tools, name, args, rows, question: str = "") -> str:
    what = " ".join(v for v in (args.get("colour"), args.get("object")) if v)
    scope = f" between {args['start']} and {args['end']}" if args.get("start") and args.get("end") else ""
    if name == "summarize":
        return rows
    if name == "summarize_video":
        return _format_summarize_video(rows)
    if name == "get_processing_run_summary":
        return _format_run_summary(rows)
    if name == "get_tracks":
        return _format_tracks({**args, "_run_id": tools.run_id}, rows, question)
    if name == "get_track_history":
        return _format_track_history(tools, rows)
    if name == "get_first_observation":
        if not rows:
            return f"No matching observations were recorded in Run #{tools.run_id}."
        return (
            f"The first matching observation in Run #{tools.run_id} was {rows['class']} "
            f"(Track #{rows['tracker_id']}) at {rows['event_time']}, frame #{rows['frame_id']}, "
            f"confidence {rows['confidence']:.3f}."
        )
    if name in {"count_detections", "count_object_observations"}:
        if not rows["total_detections"]:
            return f"0 detections recorded{' for ' + what if what else ''}{scope} (0 frames, 0 unique tracks)."
        breakdown = ", ".join(
            f"{b['class_name']}: {b['total_detections']} detections across {b['unique_frames']} frame(s) ({b['unique_tracks']} track(s))"
            for b in rows["by_class"]
        )
        return (
            f"Run #{tools.run_id}{' for ' + what if what else ''}{scope}: "
            f"**{rows['total_detections']}** detection observation(s) across "
            f"**{rows['unique_frames']}** unique frame(s) and "
            f"**{rows['unique_tracks']}** unique track(s)."
            + (f"\nBreakdown: {breakdown}." if breakdown else "")
        )
    if name == "get_recommendations":
        lines = [f"**Recommendations for Run #{rows['run_id']}** ({rows['active_alerts']} open/acknowledged of {rows['total_alerts']} alert(s)):"]
        for rec in rows["recommendations"]:
            lines.append(
                f"- Alert #{rec['alert_id']} [{rec['severity']}, {rec['status']}] at {rec['time']}: {rec['action']}"
            )
        for note in rows["operational_notes"]:
            lines.append(f"- Operational note: {note}")
        return "\n".join(lines)
    if name == "get_missing_telemetry_frames":
        if not rows:
            return f"0 frames have missing telemetry in Run #{tools.run_id}."
        preview = ", ".join(f"frame #{r['frame_id']} (idx {r['number']}, t={r['video_time']:.2f}s, {r['event_time']})"
                            for r in rows[:10])
        more = f" (showing first 10 of {len(rows)})" if len(rows) > 10 else ""
        return f"Observed {len(rows)} frame(s) with missing telemetry in Run #{tools.run_id}{more}: {preview}."
    if name == "get_telemetry":
        prov = rows["provenance"]
        sim_note = (
            "Telemetry is **SIMULATED** (generated by `telemetry/simulator.py`, NOT extracted from video metadata or real aircraft sensors)."
            if rows["is_simulated"]
            else (
                "Telemetry provenance: **Real AirLock+ UAV telemetry** (`airlock_uav_telemetry`). "
                "Unavailable: drone heading/speed and detected-object GPS coordinates (camera pose/extrinsics not available)."
                if prov == "airlock_uav_telemetry"
                else f"Telemetry provenance: `{prov}`."
            )
        )
        sq = rows["sync_quality"]
        sync_str = (
            f" Sync quality: {sq.get('matched', 0)}% matched, {sq.get('interpolated', 0)}% interpolated, "
            f"{sq.get('missing', 0)}% missing"
            + (f" (median gap {sq['median_gap_ms']} ms, max gap {sq['max_gap_ms']} ms)."
               if sq.get("median_gap_ms") is not None else ".")
            if sq
            else " Sync quality percentages were not recorded for this run."
        )
        if not rows["sample_count"]:
            return f"No telemetry samples recorded for Run #{tools.run_id}.{sync_str} {sim_note}"
        first, last = rows["samples"][0], rows["samples"][-1]
        first_hdg = f", heading={first['heading_deg']:.1f}°" if first.get("heading_deg") is not None else ""
        alt_stats = (
            f" Derived altitude range: {rows['altitude_min_m']:.1f}–{rows['altitude_max_m']:.1f} m "
            f"(mean {rows['altitude_mean_m']:.1f} m)."
            if rows.get("altitude_min_m") is not None else ""
        )
        nearest_note = ""
        if rows.get("nearest_sample"):
            ns = rows["nearest_sample"]
            nearest_note = (
                f" Nearest sample to queried time: {ns['clock']} (t={ns['t']:.2f}s) at "
                f"lat={ns['lat']:.6f}, lon={ns['lon']:.6f}, alt={ns['altitude_m']:.1f} m."
            )
        return (
            f"**Observed:** {rows['sample_count']} telemetry sample(s) in Run #{tools.run_id} (source `{rows.get('video') or 'run'}`). "
            f"First sample: t={first['t']:.1f}s, lat={first['lat']:.6f}, lon={first['lon']:.6f}, alt={first['altitude_m']:.1f}m{first_hdg}. "
            f"Last sample: t={last['t']:.1f}s, lat={last['lat']:.6f}, lon={last['lon']:.6f}, alt={last['altitude_m']:.1f}m.{nearest_note} "
            f"**Derived:**{alt_stats}{sync_str} Missing telemetry frames: {rows.get('missing_telemetry_frames', 0)}.\n{sim_note}"
        )
    if not rows:
        if name == "get_frame_details":
            return f"Frame #{args.get('frame_id')} was not found in Run #{tools.run_id}."
        if name == "get_event_frames":
            return f"No evidence frames were recorded for Event #{args.get('event_id')} in Run #{tools.run_id}."
        return f"No record found{' for ' + what if what else ''}{scope}."
    if name == "get_frame_details":
        detections = "; ".join(
            f"{d['class']} Track #{d['tracker_id']} (confidence {d['confidence']:.3f})"
            for d in rows["detections"]
        ) or "no detections recorded"
        events = "; ".join(
            f"Event #{e['event_id']} {e['rule_id']} ({e['severity']}, {e['certainty']})"
            for e in rows["events"]
        ) or "no evidence-linked events"
        return (
            f"Frame #{rows['number']} (database frame ID {rows['id']}) in Run #{tools.run_id} at "
            f"{rows['event_time']} ({rows['video_time']:.2f} s): {detections}; {events}; "
            f"telemetry sync `{rows['sync_status']}`."
        )
    if name == "get_event_frames":
        return f"Evidence frames for Event #{args.get('event_id')} in Run #{tools.run_id}: " + "; ".join(
            f"frame #{row['frame_id']} at {row['event_time']} ({row['evidence_role']}, "
            f"{row['class']} Track #{row['tracker_id']}, confidence {row['confidence']:.3f})"
            for row in rows
        ) + "."
    if name == "objects":
        return "Detected (by track): " + ", ".join(f"{r['object']} ×{r['tracks']}" for r in rows) + "."
    if name == "count_visits":
        lines = [f"- {r['start_time']}, frame {r['frame_id']}" for r in rows]
        note = ("Entries are observed line crossings. Matching colour and class does not prove it was "
                "the same vehicle.")
        return f"{len(rows)} observed entr{'y' if len(rows) == 1 else 'ies'} by {what or 'any object'}:\n" + \
               "\n".join(lines) + "\n" + note
    if name == "get_alerts":
        return f"{len(rows)} alert(s){scope}:\n" + "\n".join(
            f"- Alert #{r['id']} [{r['severity']}, {r['status']}] at {r['start_time']}: {r['message']} "
            f"(evidence frames: {r.get('evidence_frames') or '—'})"
            for r in rows
        )
    if name == "get_events":
        return f"{len(rows)} event(s){scope}:\n" + "\n".join(
            f"- Event #{r['id']} at {r['start_time']} {r['rule_id'].replace('_', ' ')}: "
            f"{r['colour'] + ' ' if r['colour'] else ''}{r['class'] or 'scene'}"
            f" ({r['certainty']}, severity {r['severity']}, frame {r['frame_id']}) — {r['reason']}" for r in rows
        )
    ids = [r["frame_id"] for r in rows]
    return (
        f"{len(rows)} frame(s) contain {what or 'objects'}{scope}, from {rows[0]['event_time']} "
        f"to {rows[-1]['event_time']}. Frame IDs: {ids}; see the Search tab."
    )
