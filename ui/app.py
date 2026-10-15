"""Interactive episode visualizer for the current HRL termination project.

Run from the repository root with::

    python -m pip install -e ".[ui]"
    streamlit run ui/app.py

This is a teaching/debugging interface. Scientific experiments must continue to
use the command-line runners, which retain raw records and aggregate metrics.
"""

# ruff: noqa: E402 -- repository root must be added before local package imports

from __future__ import annotations

import html
import json
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hrl_termination.agents.goal_conditioned_dqn import GoalConditionedDQN
from hrl_termination.envs.dynamic_goal_env import DynamicGoalEnv
from hrl_termination.envs.goal_change_generator import (
    ChangeFrequency,
    ChangeSeverity,
    TriggerMode,
)
from hrl_termination.envs.multi_item_env import MultiItemEnv
from hrl_termination.experiments.configs import ExperimentConfig
from hrl_termination.experiments.runner import (
    create_mismatch_detector,
    create_termination_strategy,
)
from hrl_termination.logging.roc import option_invalidation_flags
from hrl_termination.mismatch.multi_item import (
    UNREACHABLE,
    key_obstacles,
    nearest_item,
    nearest_item_actions,
)
from hrl_termination.options.meta_policy import SMDPMetaPolicyDQN
from hrl_termination.options.navigate_to import NavigateToOption
from hrl_termination.options.rl_navigate_to import RLNavigateToOption


GOAL_COLOURS = {
    "red": "#ef4444",
    "blue": "#3b82f6",
    "green": "#22c55e",
    "yellow": "#eab308",
}
ACTION_NAMES = {
    0: "turn_left",
    1: "turn_right",
    2: "move_forward",
    3: "pickup",
    4: "drop",
    5: "toggle",
    6: "wait/done",
}
DETECTOR_NAMES = ("goal_identity", "geometric", "value_based", "predictive")
STRATEGY_NAMES = (
    "fixed_duration",
    "goal_reached",
    "immediate",
    "mismatch_threshold",
    "value_based",
    "deliberation_cost",
    "learned",
)
TEMPORARY_FLAT_CHECKPOINT = (
    "checkpoints/primitive_dqns/"
    "primitive_doors_correct_reward_bfs_action_oracle_auxoracle0.05_"
    "lr3e-5_h256_decay0.35_g0.95_tau0.002.best_oracle.pt"
)


st.set_page_config(page_title="Objective-Aware Option Termination", page_icon="⚙️", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
    :root {--panel:#071a2f;--line:#164b7d;--blue:#1677ff;--text:#f4f8ff;
      --muted:#9db9db;--green:#15d17a;--red:#ff405c;--violet:#7868ff;--yellow:#ffd43b}
    .stApp {background:radial-gradient(circle at 75% -15%,rgba(15,91,205,.28),transparent 34rem),
      linear-gradient(135deg,#020915,#031121 52%,#020b18);color:var(--text)}
    [data-testid="stHeader"] {background:transparent}[data-testid="stToolbar"]{visibility:hidden}
    [data-testid="stSidebar"] {width:278px!important;background:radial-gradient(circle at 15% 0,rgba(28,101,238,.2),transparent 15rem),#041326;border-right:1px solid #12365d}
    [data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding:1rem .8rem}
    .block-container{max-width:none;padding:1rem 1.45rem 2rem}h1,h2,h3,p{color:var(--text)}
    .brand{display:flex;align-items:center;gap:.65rem;font-weight:800;font-size:1rem;margin:.15rem .25rem 1rem}
    .brand-mark{width:38px;height:38px;display:grid;place-items:center;border-radius:50%;color:#7bc1ff;background:#082b55;border:1px solid #145396;box-shadow:0 0 22px #1776ff55}
    .brand small{display:block;color:#7898bd;font-size:.65rem;letter-spacing:.09em}
    [data-testid="stSidebar"] [data-testid="stExpander"]{border:1px solid #174472;border-radius:11px;background:linear-gradient(135deg,#09223d,#07182b);margin:.45rem 0}
    [data-testid="stSidebar"] [data-testid="stExpander"] details>summary{
      background:#071b31!important;color:#d7e8ff!important;font-weight:700;
      transition:background-color .16s ease}
    [data-testid="stSidebar"] [data-testid="stExpander"] details>summary:hover{
      background:#0b2948!important}
    [data-testid="stSidebar"] [data-testid="stExpander"] details>summary *{
      color:#d7e8ff!important}
    [data-testid="stSidebar"] [data-testid="stExpander"] details>summary svg{
      color:#67b7ff!important;fill:#67b7ff!important}
    [data-testid="stSidebar"] label{color:#a9c4e5!important;font-size:.78rem!important}
    [data-testid="stSidebar"] [data-baseweb="select"]>div,[data-testid="stSidebar"] input{background:#061426;border-color:#1a466e;color:#eef6ff}
    .sidebar-note{font-size:.7rem;color:#7193b8;line-height:1.45;padding:.25rem}.validation{font-size:.72rem;color:#ffb4c0;padding:.5rem .65rem;border-radius:8px;background:#ff405c17;border:1px solid #ff405c55;margin:.5rem 0}
    .page-title{font-size:2.35rem;font-weight:850;line-height:1.08;letter-spacing:-.035em;color:#f7f9ff;text-shadow:0 0 24px #448fff44;margin:.25rem 0 1.05rem}
    .st-key-run_episode button{height:3.15rem;border:1px solid #49a9ff!important;border-radius:12px!important;background:linear-gradient(135deg,#148dff,#263dff)!important;color:#fff!important;font-weight:750!important;box-shadow:0 0 24px #1777ff77}
    .kpi-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.85rem;margin:.1rem 0 1.05rem}
    .kpi{min-height:78px;display:flex;align-items:center;gap:.85rem;padding:.8rem 1rem;border-radius:11px;border:1px solid #16466f;background:linear-gradient(140deg,#08213a,#07182b)}
    .kpi-icon{width:42px;height:42px;display:grid;place-items:center;border-radius:10px;font-size:1.55rem;font-weight:800;background:#0a2b50;color:#64b1ff}.kpi.success .kpi-icon{color:#fff;background:#08aa68;box-shadow:0 0 18px #15d17a55}.kpi.success .kpi-value{color:var(--green)}
    .kpi:nth-child(4) .kpi-icon,.kpi:nth-child(5) .kpi-icon{color:#897cff}.kpi-value{font-size:1.42rem;font-weight:800;line-height:1.05}.kpi-label{font-size:.76rem;color:#b7cde7;margin-top:.28rem;white-space:nowrap}
    [data-testid="stSegmentedControl"]{margin:.05rem 0 .25rem}[data-testid="stSegmentedControl"] [data-baseweb="button-group"]{gap:0;width:51%;min-width:520px}
    [data-testid="stSegmentedControl"] button{border-radius:0!important;border-color:#123c64!important;background:#06192c!important;color:#a9c8eb!important;min-height:47px;font-weight:650}
    [data-testid="stSegmentedControl"] button:first-child{border-radius:10px 0 0 0!important}[data-testid="stSegmentedControl"] button:last-child{border-radius:0 10px 0 0!important}[data-testid="stSegmentedControl"] button[aria-checked="true"]{color:#fff!important;background:linear-gradient(#0c4291,#0762d5)!important;box-shadow:inset 0 -3px #45b8ff,0 0 13px #096aff}
    .st-key-active_view [data-testid="stButtonGroup"],
    .st-key-active_view [data-testid="stButtonGroup"]>[role="radiogroup"]{
      background:#06192c!important;color:#b8d3ef!important}
    .st-key-active_view [data-testid="stButtonGroup"] button[data-variant="segmented_control"]{
      background:#06192c!important;border-color:#123c64!important;color:#b8d3ef!important;
      transition:background-color .16s ease,color .16s ease,border-color .16s ease}
    .st-key-active_view [data-testid="stButtonGroup"] button[data-variant="segmented_control"]:not([aria-checked="true"]):not(:disabled):hover{
      background:#0b2948!important;color:#eef7ff!important;border-color:#23679e!important}
    .st-key-active_view [data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"],
    .st-key-active_view [data-testid="stButtonGroup"] button[data-variant="segmented_control"][data-selected="true"]{
      background:linear-gradient(#0c4291,#0762d5)!important;color:#fff!important;
      border-color:#359eff!important;box-shadow:inset 0 -3px #45b8ff,0 0 13px #096aff}
    .st-key-active_view [data-testid="stButtonGroup"] button[data-variant="segmented_control"]:disabled,
    .st-key-active_view [data-testid="stButtonGroup"][aria-disabled="true"] button[data-variant="segmented_control"],
    .st-key-active_view [data-testid="stButtonGroup"]>[role="radiogroup"][aria-disabled="true"] button{
      background:#06192c!important;color:#7897b7!important;border-color:#123c64!important}
    .st-key-active_view [data-testid="stButtonGroup"] button[data-variant="segmented_control"] *{
      color:inherit!important}
    .st-key-trace_filter [data-testid="stButtonGroup"],
    .st-key-trace_filter [data-testid="stButtonGroup"]>[role="radiogroup"]{
      background:#06192c!important;color:#b8d3ef!important}
    .st-key-trace_filter [data-testid="stButtonGroup"] button[data-variant="segmented_control"]{
      background:#06192c!important;border-color:#123c64!important;color:#b8d3ef!important;
      transition:background-color .16s ease,color .16s ease,border-color .16s ease}
    .st-key-trace_filter [data-testid="stButtonGroup"] button[data-variant="segmented_control"]:not([aria-checked="true"]):not(:disabled):hover{
      background:#0b2948!important;color:#eef7ff!important;border-color:#23679e!important}
    .st-key-trace_filter [data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"],
    .st-key-trace_filter [data-testid="stButtonGroup"] button[data-variant="segmented_control"][data-selected="true"]{
      background:linear-gradient(#0c4291,#0762d5)!important;color:#fff!important;
      border-color:#359eff!important;box-shadow:inset 0 -3px #45b8ff,0 0 13px #096aff}
    .st-key-trace_filter [data-testid="stButtonGroup"] button[data-variant="segmented_control"]:disabled,
    .st-key-trace_filter [data-testid="stButtonGroup"][aria-disabled="true"] button[data-variant="segmented_control"],
    .st-key-trace_filter [data-testid="stButtonGroup"]>[role="radiogroup"][aria-disabled="true"] button{
      background:#06192c!important;color:#7897b7!important;border-color:#123c64!important}
    .st-key-trace_filter [data-testid="stButtonGroup"] button[data-variant="segmented_control"] *{
      color:inherit!important}
    .st-key-replay_card,.st-key-detail_card,.st-key-trace_card{border:1px solid #176ada;background:linear-gradient(145deg,#071b31fa,#041222fa);border-radius:11px;padding:.85rem 1rem .65rem;box-shadow:0 8px 28px #0003}.st-key-replay_card,.st-key-detail_card{min-height:495px}.st-key-replay_card{container-type:inline-size;overflow:hidden}.st-key-detail_card{border-top-color:#875aff}.st-key-trace_card{margin-top:.8rem;border-color:#154b7a}
    .panel-head{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #13324e;padding:.05rem .1rem .75rem;margin-bottom:.75rem}.panel-title{font-size:1rem;font-weight:800}.panel-title span{color:#55adff;margin-right:.5rem}.panel-meta{font-size:.78rem;color:#a8c3e2}
    .status-pill{font-size:.68rem;font-weight:800;padding:.32rem .72rem;border-radius:999px;border:1px solid}.status-pill.terminated{color:#ff536a;border-color:#ce3450;background:#30152a}.status-pill.natural{color:#35db91;border-color:#15865c;background:#0b2f2a}.status-pill.continue{color:#64b6ff;border-color:#2368a7;background:#0a2744}
    .grid-stage{display:grid;grid-template-columns:minmax(0,1fr) minmax(120px,145px);gap:clamp(.65rem,2.2cqw,1.4rem);align-items:center;min-width:0;max-width:100%;min-height:345px;padding:.1rem .3rem;overflow:hidden}.board-wrap{display:grid;grid-template-columns:24px max-content;grid-template-rows:20px max-content;justify-content:center;min-width:0;max-width:100%;color:#bdd3ea;font-size:.67rem}.x-axis{grid-column:2;display:grid;text-align:center}.y-axis{grid-row:2;display:grid;align-items:center;text-align:right;padding-right:6px}
    .grid{grid-column:2;grid-row:2;display:grid;gap:2px;width:max-content;background:#07101c;padding:2px;border-radius:3px;box-shadow:0 0 20px #0005}.cell{display:flex;align-items:center;justify-content:center;font-weight:850;border-radius:2px;border:1px solid #1b344d;box-sizing:border-box}.empty{background:#eef4f8}.wall{background:#183249;color:#496177}.goal{color:white}.agent-cell{background:#f4f7f9}.agent-triangle{width:0;height:0;border-top:9px solid transparent;border-bottom:9px solid transparent;border-left:17px solid #ffd537;filter:drop-shadow(0 0 5px #f6b900)}.agent-triangle.d1{transform:rotate(90deg)}.agent-triangle.d2{transform:rotate(180deg)}.agent-triangle.d3{transform:rotate(270deg)}
    .legend{display:grid;min-width:0;gap:.6rem;color:#acc7e4;font-size:.77rem}.legend-item{display:flex;min-width:0;align-items:center;gap:.65rem}.legend-swatch{width:23px;height:23px;flex:0 0 23px;border-radius:4px;border:1px solid #ffffff24}.legend-agent{width:0;height:0;flex:0 0 auto;border-top:7px solid transparent;border-bottom:7px solid transparent;border-left:13px solid #ffd537;margin:0 5px;filter:drop-shadow(0 0 4px #f6b900)}
    .replay-row{display:grid;grid-template-columns:1fr 58px 1fr;gap:.8rem;align-items:center;max-width:440px;margin:auto}.st-key-replay_previous button,.st-key-replay_next button{background:#0a2744!important;border:1px solid #245a8a!important;color:#d8e9fc!important;border-radius:8px!important}.st-key-replay_toggle button{width:52px;height:52px;border-radius:50%!important;border:2px solid #69c6ff!important;background:#0967df!important;color:#fff!important;font-size:1.25rem!important;box-shadow:0 0 17px #1689ff}.st-key-replay_slider [data-testid="stTickBar"]{display:none}
    .detail-list{display:grid}.detail-row{display:grid;grid-template-columns:28px 118px 1fr;gap:.45rem;align-items:center;min-height:45px;border-bottom:1px solid #12304c;font-size:.81rem}.detail-icon{color:#55adff;font-size:1.15rem;text-align:center}.detail-label{color:#8fb6df}.detail-value{color:#f1f6ff}.detail-value.alert{color:#ff4762;font-weight:750}.detail-value.good{color:#28d98a;font-weight:750}.dot{display:inline-block;width:16px;height:16px;border-radius:50%;vertical-align:-3px;margin-right:.35rem}.arrow{color:#7db9ef;margin:0 .55rem}.score-strip{display:flex;flex-wrap:wrap;gap:.35rem;margin-top:.75rem}.score-chip{padding:.25rem .45rem;border-radius:6px;background:#09233d;color:#9fc3e9;font-size:.66rem;border:1px solid #173e62}
    .empty-state{min-height:360px;display:grid;place-items:center;text-align:center;color:#7697ba}.empty-state .empty-icon{font-size:2.4rem;color:#287bd0;margin-bottom:.5rem}.empty-state strong{display:block;color:#aec8e4;margin-bottom:.35rem}
    .trace-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:.7rem}.trace-pills{display:flex;gap:.4rem}.trace-pill{font-size:.7rem;padding:.3rem .7rem;border-radius:999px;border:1px solid #22527e;color:#aac9e9}.trace-pill.active{color:#fff;border-color:#5dbaff;background:#0a5ed0;box-shadow:0 0 10px #126ee2}.trace-scroll{overflow:auto;max-height:310px;border:1px solid #102e4a;border-radius:8px}.trace-table{width:100%;border-collapse:collapse;font-size:.72rem;white-space:nowrap}.trace-table th{position:sticky;top:0;text-align:left;padding:.48rem .65rem;color:#8eb5dc;background:#07192b;border-bottom:1px solid #183956}.trace-table td{padding:.42rem .65rem;color:#cfe0f2;border-bottom:1px solid #102940}.trace-table tr.selected{outline:1px solid #217bea;background:#166ce624}.trace-table tr.terminated{background:#ff375740}.trace-table tr.natural{background:#15d17a21}.trace-table tr.change:not(.terminated){background:#665bff1f}.muted{color:#7897b7}
    .research-question{color:#8fb6df;font-size:.9rem;margin-top:-.75rem;margin-bottom:.9rem}
    .match-pill{display:inline-flex;align-items:center;justify-content:center;width:100%;padding:.55rem .7rem;border-radius:8px;border:1px solid #13a878;background:#063529;color:#45e4a5;font-size:.7rem;font-weight:850;letter-spacing:.05em}.match-pill.unmatched{border-color:#b9851a;background:#342509;color:#ffd66c}.match-pill.none{border-color:#2c6090;background:#09233d;color:#8fc8ff}
    .context-strip{display:grid;grid-template-columns:1.25fr repeat(6,1fr);border:1px solid #176ada;border-radius:10px;background:#06182b;margin-bottom:.7rem;overflow:hidden}.context-cell{padding:.65rem .8rem;border-right:1px solid #16466f;min-width:0}.context-cell:last-child{border-right:0}.context-label{font-size:.64rem;color:#7fa8d2;margin-bottom:.25rem}.context-value{font-size:.78rem;color:#edf6ff;font-weight:750;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.context-title{font-size:.82rem;font-weight:850;color:#f5f9ff}
    .st-key-hrl_agent_card,.st-key-flat_agent_card{container-type:inline-size;border:1px solid #176ada;background:linear-gradient(145deg,#071b31fa,#041222fa);border-radius:11px;padding:.8rem;min-height:520px;box-shadow:0 8px 28px #0003}.st-key-hrl_agent_card{border-top-color:#8b67ff}.st-key-flat_agent_card{border-top-color:#24bfe7}
    .st-key-flat_agent_card .agent-triangle{border-left-color:#20c9e8;filter:drop-shadow(0 0 5px #20c9e8)}.st-key-flat_agent_card .legend-agent{border-left-color:#20c9e8;filter:drop-shadow(0 0 4px #20c9e8)}
    .comparison-grid{grid-template-columns:minmax(0,1fr)!important;align-content:start;justify-items:stretch;min-height:0;overflow:visible;padding:.1rem 0}.comparison-grid .board-wrap{justify-self:center;max-width:100%}.comparison-grid .legend{grid-template-columns:repeat(2,minmax(0,1fr));width:100%;gap:.38rem .65rem;margin-top:.55rem;font-size:.66rem}.comparison-grid .legend-swatch{width:18px;height:18px;flex-basis:18px}.comparison-grid .agent-triangle{border-top-width:6px;border-bottom-width:6px;border-left-width:11px}.comparison-grid .cell{font-size:.63rem}
    .agent-head{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #153754;padding:.05rem .1rem .65rem;margin-bottom:.55rem}.agent-name{font-weight:850;font-size:1rem}.agent-name small{color:#82a6ca;font-size:.65rem;font-weight:500;margin-left:.45rem}.agent-step{font-size:.67rem;color:#a9caea;border:1px solid #255b88;border-radius:6px;padding:.23rem .5rem}.agent-step.finished{color:#38dc91;border-color:#168c5e}
    .compact-details{border:1px solid #163b5e;border-radius:8px;overflow:hidden}.compact-details .detail-row{grid-template-columns:105px 1fr;min-height:34px;padding:0 .55rem}.compact-details .detail-label{font-size:.7rem}.compact-details .detail-value{font-size:.72rem;overflow-wrap:anywhere}.compact-details .detail-value.na{color:#7597b8;font-style:italic}.compact-details .detail-value.warn{color:#ffd43b;font-weight:800}
    .event-banner{margin-top:.45rem;padding:.45rem .65rem;border-radius:7px;border:1px solid #7555db;background:#2a1f574d;color:#cfbdff;font-size:.7rem}.event-banner.terminate{border-color:#d83d58;background:#4a142240;color:#ff7185}.event-banner.success{border-color:#168c5e;background:#0b392a;color:#44df9c}
    .replay-shell{border:1px solid #176ada;background:#06182b;border-radius:10px;padding:.65rem .8rem;margin:.65rem 0}.timeline{position:relative;height:50px;margin:.1rem .25rem 0;border-top:4px solid #168dff}.timeline-marker{position:absolute;top:-9px;transform:translateX(-50%);width:10px;height:10px;border-radius:50%;background:#7868ff;box-shadow:0 0 9px currentColor}.timeline-marker span{position:absolute;top:13px;left:50%;transform:translateX(-50%);font-size:.58rem;white-space:nowrap;color:#bcaeff}.timeline-marker.termination{background:#ff405c}.timeline-marker.termination span{color:#ff8697}.timeline-marker.flat{background:#20c9e8}.timeline-marker.flat span{color:#78e9fb}.timeline-position{position:absolute;top:-10px;transform:translateX(-50%);width:12px;height:12px;border:2px solid white;border-radius:50%;background:#168dff;box-shadow:0 0 12px #168dff}
    .behavior-strip{display:grid;grid-template-columns:1.2fr 1fr 1fr;gap:.65rem;margin:.65rem 0}.behavior-card{border:1px solid #194a75;background:#071a2f;border-radius:9px;padding:.65rem .8rem}.behavior-card h4{font-size:.7rem;color:#83add5;margin:0 0 .25rem}.behavior-value{font-size:.85rem;font-weight:800;color:#f1f7ff}.behavior-note{font-size:.62rem;color:#7f9fbe;margin-top:.18rem}.behavior-value.response{color:#ffd43b}.behavior-value.stable{color:#45df9c}.disclaimer{font-size:.64rem;color:#7897b7;text-align:right;margin-top:-.35rem;margin-bottom:.4rem;font-style:italic}
    @container (max-width:700px){.grid-stage{grid-template-columns:minmax(0,1fr);--cell-size:var(--compact-cell-size)!important}.legend{grid-template-columns:repeat(auto-fit,minmax(112px,1fr));width:100%}}
    @media(max-width:1050px){.kpi-grid{grid-template-columns:repeat(2,1fr)}[data-testid="stSegmentedControl"] [data-baseweb="button-group"]{width:100%;min-width:0}}
    </style>
    """,
    unsafe_allow_html=True,
)


def checkpoint_choices(subdirectory: str) -> list[str]:
    root = REPO_ROOT / "checkpoints" / subdirectory
    return [str(path.relative_to(REPO_ROOT)) for path in sorted(root.glob("*.pt"))]


def flat_checkpoint_choices() -> list[str]:
    """Return only checkpoints stored under an explicitly flat-policy path."""
    choices: set[str] = set()
    for subdirectory in ("flat_dqn", "flat_dqns", "flat_baseline"):
        choices.update(checkpoint_choices(subdirectory))
    choices.update(
        str(path.relative_to(REPO_ROOT))
        for path in (REPO_ROOT / "checkpoints").glob("flat*.pt")
    )
    return sorted(choices)


def absolute_checkpoint(path: str) -> str:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    return str(candidate.resolve())


@st.cache_resource(show_spinner=False)
def load_primitive_checkpoint(path: str) -> GoalConditionedDQN:
    agent = GoalConditionedDQN.load(path, device="cpu")
    agent.eval_mode = True
    return agent


@st.cache_resource(show_spinner=False)
def load_meta_checkpoint(path: str, grid_size: int, goal_colours: tuple[str, ...]):
    policy = SMDPMetaPolicyDQN(
        goal_colors=list(goal_colours), grid_size=grid_size, device="cpu"
    )
    policy.load(path)
    return policy


def render_grid(state: dict, *, comparison: bool = False) -> str:
    walkable = state["walkable"]
    width, height = int(state["width"]), int(state["height"])
    agent_pos = tuple(int(v) for v in state["agent_pos"])
    agent_dir = int(state["agent_dir"])
    # key_cells is the live map. key_positions may retain original placements.
    raw_keys = state.get("key_cells", state.get("key_positions", {}))
    keys = {colour: tuple(int(v) for v in pos) for colour, pos in raw_keys.items()}
    grid_gap_width = 2 * (width - 1) + 4
    column_share = 100 / width
    wide_offset = (220 + grid_gap_width) / width
    compact_offset = (45 + grid_gap_width) / width
    cell_size = "var(--cell-size)"
    cells: list[str] = []
    for y in range(height):
        for x in range(width):
            pos = (x, y)
            if pos == agent_pos:
                cells.append(
                    f'<div class="cell agent-cell" style="width:{cell_size};height:{cell_size}">'
                    f'<span class="agent-triangle d{agent_dir}"></span></div>'
                )
            elif not bool(walkable[x, y]):
                cells.append(
                    f'<div class="cell wall" style="width:{cell_size};height:{cell_size}"></div>'
                )
            else:
                key = next((c for c, p in keys.items() if p == pos), None)
                if key is None:
                    cells.append(
                        f'<div class="cell empty" style="width:{cell_size};height:{cell_size}"></div>'
                    )
                else:
                    colour = GOAL_COLOURS.get(key, "#64748b")
                    cells.append(
                        f'<div class="cell goal" style="width:{cell_size};height:{cell_size};background:{colour}">'
                        f'{html.escape(key[0].upper())}</div>'
                    )
    x_axis = "".join(f"<span>{x}</span>" for x in range(width))
    y_axis = "".join(f"<span>{y}</span>" for y in range(height))
    legend = ['<div class="legend-item"><span class="legend-agent"></span>Agent</div>']
    for colour in keys:
        legend.append(
            f'<div class="legend-item"><span class="legend-swatch" style="background:{GOAL_COLOURS.get(colour, "#64748b")}"></span>'
            f'{html.escape(colour.title())} goal ({html.escape(colour[0].upper())})</div>'
        )
    legend.extend([
        '<div class="legend-item"><span class="legend-swatch" style="background:#183249"></span>Wall</div>',
        '<div class="legend-item"><span class="legend-swatch" style="background:#eef4f8"></span>Empty</div>',
    ])
    stage_class = "grid-stage comparison-grid" if comparison else "grid-stage"
    size_style = (
        "--cell-size:clamp(12px,1.25vw,24px);"
        "--compact-cell-size:clamp(12px,1.25vw,24px)"
        if comparison else
        f"--cell-size:clamp(16px,calc({column_share:.6f}cqw - {wide_offset:.3f}px),34px);"
        f"--compact-cell-size:clamp(16px,calc({column_share:.6f}cqw - {compact_offset:.3f}px),34px)"
    )
    return (
        f'<div class="{stage_class}" style="{size_style}"><div class="board-wrap">'
        f'<div class="x-axis" style="grid-template-columns:repeat({width},{cell_size})">{x_axis}</div>'
        f'<div class="y-axis" style="grid-template-rows:repeat({height},{cell_size})">{y_axis}</div>'
        f'<div class="grid" style="grid-template-columns:repeat({width},{cell_size})">{"".join(cells)}</div>'
        f'</div><div class="legend">{"".join(legend)}</div></div>'
    )


def create_options(
    env, policy_kind: str, checkpoint: Optional[str],
    *, tie_margin: float = 0.0, seed: int = 0,
) -> dict:
    if policy_kind == "Scripted BFS diagnostic":
        return {colour: NavigateToOption(colour) for colour in env.goal_colors}
    if not checkpoint:
        raise ValueError("A primitive DQN checkpoint is required.")
    agent = load_primitive_checkpoint(absolute_checkpoint(checkpoint))
    if agent.grid_size != env.grid.width or list(agent.goal_names) != list(env.goal_colors):
        raise ValueError(
            "Primitive checkpoint dimensions do not match the selected grid/goal colours."
        )
    agent.set_tie_breaking(tie_margin, seed=seed)
    return {colour: RLNavigateToOption(colour, agent) for colour in env.goal_colors}


def make_strategy(settings: dict):
    config = ExperimentConfig(
        grid_size=settings["grid_size"],
        num_keys=settings["num_keys"],
        key_placement=settings["key_placement"],
        max_steps=settings["max_steps"],
        termination_strategy=settings["strategy"],
        mismatch_type=settings["detector"],
        mismatch_threshold=settings["mismatch_threshold"],
        fixed_duration_steps=settings["fixed_duration"],
        deliberation_cost=settings["deliberation_cost"],
        deliberation_step_penalty=settings["step_penalty"],
        deliberation_switch_penalty=settings["switch_penalty"],
        intra_option_policy=(
            "bfs" if settings["primitive_policy"] == "Scripted BFS diagnostic" else "dqn"
        ),
        dqn_checkpoint=settings.get("primitive_checkpoint"),
        learned_checkpoint=(
            absolute_checkpoint(settings["learned_checkpoint"])
            if settings.get("learned_checkpoint") else None
        ),
        seed=settings["seed"],
    )
    return create_termination_strategy(settings["strategy"], config)


def single_change_config(settings: dict) -> Optional[dict]:
    if settings["change_mode"] == "none":
        return None
    mode = {
        "fixed": TriggerMode.FIXED_STEP,
        "random": TriggerMode.UNIFORM_RANDOM,
        "progress_conditioned": TriggerMode.PROGRESS_CONDITIONED,
    }[settings["change_mode"]]
    return {
        "mode": mode,
        "severity": ChangeSeverity(settings["severity"]),
        "frequency": ChangeFrequency.SINGLE,
        "fixed_change_step": settings["change_step"],
        "random_window": tuple(settings["change_window"]),
        "progress_threshold": settings["progress_threshold"],
        "selection_reference": settings["selection_reference"],
        "max_switches": 1,
        "decoy_duration": settings["decoy_duration"],
    }


def multi_change_config(settings: dict) -> Optional[dict]:
    if settings["change_mode"] == "none":
        return None
    return {
        "change_step_mode": settings["change_mode"],
        "fixed_change_step": settings["change_step"],
        "change_step_range": tuple(settings["change_window"]),
        "progress_threshold": settings["progress_threshold"],
        "severity": settings["severity"],
        "decoy_duration": settings["decoy_duration"],
        "selection_reference": settings["selection_reference"],
    }


def detector_scores(state: dict, option, goal: str) -> dict[str, float]:
    return {
        name: float(create_mismatch_detector(name).compute(state, option, goal))
        for name in DETECTOR_NAMES
    }


def external_multi_goal(state: dict, option_target: str) -> str:
    outstanding = list(state.get("unfulfilled_order", []))
    if not outstanding or option_target in outstanding:
        return option_target
    colour, distance = nearest_item(
        state.get("agent_pos"), outstanding, state.get("key_positions", {}), state["walkable"]
    )
    return option_target if colour is None or distance >= UNREACHABLE else colour


def select_multi_option(state: dict, options: dict, settings: dict, meta_policy=None):
    outstanding = list(state.get("unfulfilled_order", []))
    if not outstanding:
        return None
    if meta_policy is not None:
        colour = meta_policy.goal_colors[
            meta_policy.select_option_index(state, eval_mode=True)
        ]
    else:
        colour, _ = nearest_item(
            state["agent_pos"], outstanding, state.get("key_positions", {}), state["walkable"]
        )
        colour = colour or outstanding[0]
    option = options[colour]
    option.reset()
    return option


def event_fields(info: dict) -> tuple[Optional[str], Optional[str]]:
    event = info.get("goal_change_event") or info.get("order_change_event")
    if event is None:
        # MultiItemEnv currently marks a decoy reversion as an order change but
        # does not construct a second GoalChangeEvent for it.
        if info.get("order_changed"):
            return "decoy_revert", info.get("goal_change_skipped")
        return None, info.get("goal_change_skipped")
    severity = event.severity.value if hasattr(event.severity, "value") else str(event.severity)
    return severity, info.get("goal_change_skipped")


def run_single_episode(settings: dict) -> tuple[dict, pd.DataFrame, list[dict]]:
    env = DynamicGoalEnv(
        grid_size=settings["grid_size"], num_keys=settings["num_keys"],
        layout=settings["layout"], key_placement=settings["key_placement"],
        max_steps=settings["max_steps"],
        goal_change_config=single_change_config(settings), seed=settings["seed"],
    )
    rows, frames = [], []
    try:
        _, info = env.reset(seed=settings["seed"])
        initial_state = env.get_grid_state()
        initial_goal = env.current_goal
        initial_goal_rooms = dict(initial_state.get("goal_rooms", {}))
        schedule = {
            key: info.get(key)
            for key in (
                "trigger_mode", "scheduled_change_step", "planned_new_goal",
                "planned_detour", "planned_skip_reason", "selection_reference",
            )
        }
        options = create_options(
            env, settings["primitive_policy"], settings.get("primitive_checkpoint"),
            tie_margin=settings.get("tie_margin", 0.05), seed=settings["seed"],
        )
        strategy = make_strategy(settings)
        strategy.reset()
        active = options[env.current_goal]
        active.reset()
        total_reward = 0.0
        strategy_switches = natural_switches = 0
        done = False
        last_reward = 0.0
        while not done:
            before = env.get_grid_state()
            goal_before = env.current_goal
            option_before = active.name
            option_target_before = active.target_goal
            scores = detector_scores(before, active, goal_before)
            mismatch = scores[settings["detector"]]
            natural = active.termination(before) >= 1.0
            term = strategy.should_terminate(
                state=before, active_option=active, current_goal=goal_before,
                mismatch_signal=mismatch, step_count=active.steps_executed,
                goal_changed=env.goal_changed_this_step,
            )
            reason = "continue"
            if natural or (term and active.target_goal != goal_before):
                reason = "natural" if natural else "termination_strategy"
                natural_switches += int(natural)
                strategy_switches += int(not natural)
                active = options[goal_before]
                active.reset()
            executing_target = active.target_goal
            action = active.policy(before)
            _, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            total_reward += float(reward)
            last_reward = float(reward)
            after = env.get_grid_state()
            invalidated_true, invalidated_announced = option_invalidation_flags(
                executing_target, after, env
            )
            severity, skipped = event_fields(info)
            row = {
                "step": int(env.step_count),
                "decision_timing": "before action",
                "objective_before": goal_before,
                "objective_after": env.current_goal,
                "option_before": option_before,
                "option_target_before": option_target_before,
                "option_executed": active.name,
                "mismatch": round(mismatch, 4),
                "termination_signal": bool(term),
                "switch_reason": reason,
                "action": ACTION_NAMES.get(action, str(action)),
                "reward": float(reward),
                "change_severity": severity,
                "change_skipped": skipped,
                "goal_changed": bool(info.get("goal_changed", False)),
                "option_invalidated_true": bool(invalidated_true),
                "option_invalidated_announced": bool(invalidated_announced),
                "done": done,
            }
            rows.append(row)
            frames.append({**row, "state": after, "scores": scores})
        summary = {
            "success": bool(terminated and last_reward > 0), "steps": int(env.step_count),
            "return": round(total_reward, 3), "final_objective": env.current_goal,
            "strategy_switches": strategy_switches, "natural_switches": natural_switches,
            "strategy_name": strategy.name,
            "agent_type": "hrl", "initial_goal": initial_goal,
            "initial_agent_pos": tuple(initial_state["agent_pos"]),
            "initial_key_positions": dict(initial_state.get("key_positions", {})),
            "initial_goal_rooms": initial_goal_rooms,
            "observed_change_step": next(
                (row["step"] for row in rows if row.get("goal_changed")), None
            ),
            "schedule": schedule,
        }
        return summary, pd.DataFrame(rows), frames
    finally:
        env.close()


def run_flat_episode(settings: dict) -> tuple[dict, pd.DataFrame, list[dict]]:
    """Replay the repository's flat goal-conditioned DQN semantics in-memory."""
    if settings["task"] != "Single goal":
        raise ValueError("The repository's flat DQN baseline supports Single goal only.")
    checkpoint = settings.get("flat_checkpoint")
    if not checkpoint:
        raise ValueError("A trained flat DQN checkpoint is required.")
    env = DynamicGoalEnv(
        grid_size=settings["grid_size"], num_keys=settings["num_keys"],
        layout=settings["layout"], key_placement=settings["key_placement"],
        max_steps=settings["max_steps"],
        goal_change_config=single_change_config(settings), seed=settings["seed"],
    )
    rows: list[dict] = []
    frames: list[dict] = []
    try:
        _, info = env.reset(seed=settings["seed"])
        initial_state = env.get_grid_state()
        initial_goal = env.current_goal
        initial_goal_rooms = dict(initial_state.get("goal_rooms", {}))
        schedule = {
            key: info.get(key)
            for key in (
                "trigger_mode", "scheduled_change_step", "planned_new_goal",
                "planned_detour", "planned_skip_reason", "selection_reference",
            )
        }
        agent = load_primitive_checkpoint(absolute_checkpoint(checkpoint))
        if agent.grid_size != env.grid.width or list(agent.goal_names) != list(env.goal_colors):
            raise ValueError(
                "Flat DQN checkpoint dimensions do not match the selected grid/goal colours."
            )
        agent.set_tie_breaking(
            settings.get("tie_margin", 0.05), seed=settings["seed"]
        )
        done = False
        total_reward = 0.0
        last_reward = 0.0
        prev_action: Optional[int] = None
        while not done:
            before = env.get_grid_state()
            before["prev_action"] = prev_action
            goal_before = env.current_goal
            action = agent.act(before, goal_before)
            _, reward, terminated, truncated, info = env.step(action)
            prev_action = action
            done = bool(terminated or truncated)
            total_reward += float(reward)
            last_reward = float(reward)
            after = env.get_grid_state()
            severity, skipped = event_fields(info)
            row = {
                "step": int(env.step_count),
                "decision_timing": "before action",
                "objective_before": goal_before,
                "objective_after": env.current_goal,
                "option_before": "Not applicable",
                "option_after": "Not applicable",
                "mismatch": None,
                "termination_signal": None,
                "switch_reason": "not_applicable",
                "action": ACTION_NAMES.get(action, str(action)),
                "reward": float(reward),
                "change_severity": severity,
                "change_skipped": skipped,
                "goal_changed": bool(info.get("goal_changed", False)),
                "done": done,
            }
            rows.append(row)
            frames.append({**row, "state": after, "scores": {}})
        summary = {
            "success": bool(terminated and last_reward > 0),
            "steps": int(env.step_count), "return": round(total_reward, 3),
            "final_objective": env.current_goal,
            "agent_type": "flat_goal_conditioned_dqn",
            "initial_goal": initial_goal,
            "initial_agent_pos": tuple(initial_state["agent_pos"]),
            "initial_key_positions": dict(initial_state.get("key_positions", {})),
            "initial_goal_rooms": initial_goal_rooms,
            "observed_change_step": next(
                (row["step"] for row in rows if row.get("goal_changed")), None
            ),
            "schedule": schedule,
        }
        return summary, pd.DataFrame(rows), frames
    finally:
        env.close()


def run_flat_multi_episode(
    settings: dict,
) -> tuple[dict, pd.DataFrame, list[dict]]:
    """Run the benchmark's reactive multi-item navigation baseline."""
    checkpoint = settings.get("flat_checkpoint")
    if not checkpoint:
        raise ValueError("A trained flat DQN checkpoint is required.")
    env = MultiItemEnv(
        grid_size=settings["grid_size"], num_keys=settings["num_keys"],
        order_length=settings["order_length"], layout=settings["layout"],
        key_placement=settings["key_placement"], max_steps=settings["max_steps"],
        goal_change_config=multi_change_config(settings), seed=settings["seed"],
    )
    rows: list[dict] = []
    frames: list[dict] = []
    try:
        _, info = env.reset(seed=settings["seed"])
        initial_state = env.get_grid_state()
        initial_order = tuple(initial_state.get("target_order", []))
        manifest = env.intervention_manifest()
        intervention = manifest["intervention"]
        schedule = {
            "scheduled_change_step": info.get("scheduled_change_step"),
            "planned_new_goal": intervention.get("replacement"),
            "planned_replaced_item": intervention.get("replaced_item"),
            "planned_skip_reason": intervention.get("planning_skip_reason"),
            "selection_reference": info.get("selection_reference"),
        }
        agent = load_primitive_checkpoint(absolute_checkpoint(checkpoint))
        if agent.grid_size != env.grid.width or list(agent.goal_names) != list(env.goal_colors):
            raise ValueError(
                "Flat DQN checkpoint dimensions do not match the selected grid/goal colours."
            )
        agent.set_tie_breaking(
            settings.get("tie_margin", 0.05), seed=settings["seed"]
        )
        state = initial_state
        done = False
        total_reward = 0.0
        prev_action: Optional[int] = None
        while not done:
            before = state
            before_order = list(before.get("unfulfilled_order", []))
            if not before_order:
                break
            current_target = before_order[0]
            nearest, _ = nearest_item_actions(
                before["agent_pos"], before["agent_dir"], before_order,
                before.get("key_cells", before.get("key_positions", {})),
                before["walkable"], key_obstacles(before),
            )
            if nearest is not None:
                current_target = nearest
            before["prev_action"] = prev_action
            action = agent.act(before, current_target)
            _, reward, terminated, truncated, info = env.step(action)
            prev_action = action
            done = bool(terminated or truncated)
            total_reward += float(reward)
            state = env.get_grid_state()
            severity, skipped = event_fields(info)
            changed = bool(info.get("order_changed", False))
            row = {
                "step": int(env.step_count),
                "decision_timing": "before action",
                "objective_before": ", ".join(before_order),
                "objective_after": ", ".join(state.get("unfulfilled_order", [])),
                "conditioned_goal": current_target,
                "option_before": "Not applicable",
                "option_after": "Not applicable",
                "mismatch": None,
                "termination_signal": None,
                "switch_reason": "not_applicable",
                "action": ACTION_NAMES.get(action, str(action)),
                "reward": float(reward),
                "change_severity": severity,
                "change_skipped": skipped,
                "goal_changed": changed,
                "wrong_pickup": info.get("wrong_pickup"),
                "done": done,
            }
            rows.append(row)
            frames.append({**row, "state": state, "scores": {}})
        summary = {
            "success": not state.get(
                "true_unfulfilled_order", state.get("unfulfilled_order", [])
            ),
            "steps": int(env.step_count),
            "return": round(total_reward, 3),
            "final_objective": list(state.get("unfulfilled_order", [])),
            "collected_items": list(state.get("collected_items", [])),
            "agent_type": "reactive_goal_conditioned_dqn",
            "initial_goal": initial_order,
            "initial_agent_pos": tuple(initial_state["agent_pos"]),
            "initial_key_positions": dict(initial_state.get("key_positions", {})),
            "initial_goal_rooms": dict(initial_state.get("goal_rooms", {})),
            "observed_change_step": next(
                (row["step"] for row in rows if row.get("goal_changed")), None
            ),
            "schedule": schedule,
        }
        return summary, pd.DataFrame(rows), frames
    finally:
        env.close()


def run_multi_episode(settings: dict) -> tuple[dict, pd.DataFrame, list[dict]]:
    env = MultiItemEnv(
        grid_size=settings["grid_size"], num_keys=settings["num_keys"],
        order_length=settings["order_length"], layout=settings["layout"],
        key_placement=settings["key_placement"],
        max_steps=settings["max_steps"], goal_change_config=multi_change_config(settings),
        seed=settings["seed"],
    )
    rows, frames = [], []
    try:
        _, info = env.reset(seed=settings["seed"])
        initial_state = env.get_grid_state()
        initial_order = tuple(initial_state.get("target_order", []))
        manifest = env.intervention_manifest()
        intervention = manifest["intervention"]
        schedule = {
            "scheduled_change_step": info.get("scheduled_change_step"),
            "planned_new_goal": intervention.get("replacement"),
            "planned_replaced_item": intervention.get("replaced_item"),
            "planned_skip_reason": intervention.get("planning_skip_reason"),
            "selection_reference": info.get("selection_reference"),
        }
        options = create_options(
            env, settings["primitive_policy"], settings.get("primitive_checkpoint"),
            tie_margin=settings.get("tie_margin", 0.05), seed=settings["seed"],
        )
        strategy = make_strategy(settings)
        strategy.reset()
        meta_policy = None
        if settings["meta_policy"] == "Learned SMDP checkpoint":
            meta_policy = load_meta_checkpoint(
                absolute_checkpoint(settings["meta_checkpoint"]),
                settings["grid_size"], tuple(env.goal_colors),
            )
        state = env.get_grid_state()
        active = select_multi_option(state, options, settings, meta_policy)
        total_reward = 0.0
        strategy_switches = natural_switches = 0
        done = False
        while not done and active is not None:
            before = state
            before_order = list(before.get("unfulfilled_order", []))
            option_before = active.name
            executing_target = active.target_goal
            action = active.policy(before)
            _, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            total_reward += float(reward)
            state = env.get_grid_state()
            goal_after = external_multi_goal(state, active.target_goal)
            scores = detector_scores(state, active, goal_after)
            mismatch = scores[settings["detector"]]
            natural = active.termination(state) >= 1.0
            term = False if natural or done else strategy.should_terminate(
                state=state, active_option=active, current_goal=goal_after,
                mismatch_signal=mismatch, step_count=active.steps_executed,
                goal_changed=bool(info.get("order_changed", False)),
            )
            reason = "continue"
            if natural or term:
                reason = "natural" if natural else "termination_strategy"
                natural_switches += int(natural)
                strategy_switches += int(not natural)
                if not done:
                    active = select_multi_option(state, options, settings, meta_policy)
            severity, skipped = event_fields(info)
            changed = bool(info.get("order_changed", False))
            row = {
                "step": int(env.step_count),
                "decision_timing": "after action",
                "objective_before": ", ".join(before_order),
                "objective_after": ", ".join(state.get("unfulfilled_order", [])),
                "option_before": option_before,
                "option_after": (
                    "complete" if done else active.name if active is not None else "none"
                ),
                "mismatch": round(mismatch, 4),
                "termination_signal": bool(term),
                "switch_reason": reason,
                "action": ACTION_NAMES.get(action, str(action)),
                "reward": float(reward),
                "change_severity": severity,
                "change_skipped": skipped,
                "goal_changed": changed,
                "option_invalidated_true": bool(
                    changed
                    and executing_target not in state.get("true_unfulfilled_order", [])
                    and executing_target in before.get("true_unfulfilled_order", [])
                ),
                "option_invalidated_announced": bool(
                    changed
                    and executing_target not in state.get("unfulfilled_order", [])
                    and executing_target in before_order
                ),
                "wrong_pickup": info.get("wrong_pickup"),
                "done": done,
            }
            rows.append(row)
            frames.append({**row, "state": state, "scores": scores})
        summary = {
            "success": not state.get("unfulfilled_order"), "steps": int(env.step_count),
            "return": round(total_reward, 3),
            "final_objective": list(state.get("unfulfilled_order", [])),
            "collected_items": list(state.get("collected_items", [])),
            "strategy_switches": strategy_switches, "natural_switches": natural_switches,
            "strategy_name": strategy.name,
            "agent_type": "hrl_multi_item",
            "initial_goal": initial_order,
            "initial_agent_pos": tuple(initial_state["agent_pos"]),
            "initial_key_positions": dict(initial_state.get("key_positions", {})),
            "initial_goal_rooms": dict(initial_state.get("goal_rooms", {})),
            "observed_change_step": next(
                (row["step"] for row in rows if row.get("goal_changed")), None
            ),
            "schedule": schedule,
        }
        return summary, pd.DataFrame(rows), frames
    finally:
        env.close()


def colour_dot(value: str) -> str:
    colour = GOAL_COLOURS.get(str(value), "#64748b")
    return f'<span class="dot" style="background:{colour}"></span>{html.escape(str(value))}'


def objective_markup(before, after) -> str:
    def one(value) -> str:
        text = str(value)
        if ", " in text:
            return ", ".join(colour_dot(part) for part in text.split(", ") if part)
        return colour_dot(text) if text in GOAL_COLOURS else html.escape(text or "complete")

    left, right = one(before), one(after)
    return left if str(before) == str(after) else f'{left}<span class="arrow">→</span>{right}'


def replay_status(frame: dict) -> tuple[str, str]:
    if frame.get("switch_reason") == "termination_strategy":
        return "TERMINATED", "terminated"
    if frame.get("switch_reason") == "natural":
        return "NATURAL", "natural"
    return "CONTINUE", "continue"


def render_details(frame: Optional[dict]) -> str:
    if frame is None:
        return '<div class="empty-state"><div><div class="empty-icon">▤</div><strong>No decision selected</strong>Run an episode to inspect option decisions.</div></div>'
    status, status_class = replay_status(frame)
    new_option = frame.get("option_after", frame.get("option_executed", "—"))
    reason = frame.get("switch_reason", "continue")
    if reason == "termination_strategy":
        termination = "Triggered"
        value_class = "alert"
    elif reason == "natural":
        termination = "Natural completion"
        value_class = "good"
    else:
        termination = "Not triggered"
        value_class = ""
    detail_rows = [
        ("#", "Step", str(frame["step"]), ""),
        ("◎", "Objective", objective_markup(frame["objective_before"], frame["objective_after"]), ""),
        ("◉", "Active option", html.escape(str(frame["option_before"])), ""),
        ("▷", "Action", html.escape(str(frame["action"])), ""),
        ("〽", "Mismatch (goal)", f'{float(frame["mismatch"]):.3f}', ""),
        ("◯", "Termination", termination, value_class),
        ("⇄", "Switch reason", html.escape(reason.replace("_", " ")), value_class),
        ("◉", "New option", html.escape(str(new_option)), ""),
    ]
    rows_html = "".join(
        f'<div class="detail-row"><div class="detail-icon">{icon}</div><div class="detail-label">{label}</div><div class="detail-value {css}">{value}</div></div>'
        for icon, label, value, css in detail_rows
    )
    scores = "".join(
        f'<span class="score-chip">{html.escape(name)} {float(value):.2f}</span>'
        for name, value in frame.get("scores", {}).items()
    )
    return (
        f'<div class="panel-head"><div class="panel-title"><span>▤</span>Decision details</div>'
        f'<span class="status-pill {status_class}">{status}</span></div>'
        f'<div class="detail-list">{rows_html}</div><div class="score-strip">{scores}</div>'
    )


def trace_records(rows: pd.DataFrame, filter_name: str) -> list[dict]:
    records = rows.to_dict("records")
    if filter_name == "Events only":
        return [row for row in records if row.get("change_severity") or row.get("change_skipped") or row.get("wrong_pickup") or row.get("switch_reason") != "continue" or row.get("done")]
    if filter_name == "Switches only":
        return [row for row in records if row.get("switch_reason") in {"termination_strategy", "natural"}]
    return records


def render_trace_table(rows: Optional[pd.DataFrame], filter_name: str, selected_step: int) -> str:
    if rows is None or rows.empty:
        return '<div class="empty-state" style="min-height:150px"><div><strong>No trace yet</strong>Episode events will appear here.</div></div>'
    records = trace_records(rows, filter_name)
    if not records:
        return '<div class="empty-state" style="min-height:150px"><div><strong>No matching events</strong>Try another trace filter.</div></div>'
    body = []
    for row in records:
        reason = row.get("switch_reason", "continue")
        classes = []
        if int(row["step"]) == selected_step:
            classes.append("selected")
        if reason == "termination_strategy":
            classes.append("terminated")
        elif reason == "natural":
            classes.append("natural")
        if row.get("change_severity"):
            classes.append("change")
        termination = "triggered" if reason == "termination_strategy" else "natural" if reason == "natural" else "—"
        cells = [row["step"], objective_markup(row["objective_before"], row["objective_after"]), row["option_before"], row["action"], f'{float(row["mismatch"]):.2f}', termination, reason.replace("_", " ") if reason != "continue" else "—", f'{float(row["reward"]):.2f}']
        body.append('<tr class="{}">{}</tr>'.format(" ".join(classes), "".join(f"<td>{value}</td>" for value in cells)))
    headers = ("Step", "Objective", "Option", "Action", "Mismatch", "Termination", "Switch reason", "Reward")
    return '<div class="trace-scroll"><table class="trace-table"><thead><tr>' + "".join(f"<th>{h}</th>" for h in headers) + '</tr></thead><tbody>' + "".join(body) + "</tbody></table></div>"


def first_frame_step(frames: list[dict], predicate) -> Optional[int]:
    return next((int(frame["step"]) for frame in frames if predicate(frame)), None)


def paired_status(
    settings: dict, hrl_summary: Optional[dict], flat_summary: Optional[dict]
) -> tuple[str, str, str]:
    if settings["change_mode"] == "none":
        return "NO INTERVENTION", "none", "No objective change is configured."
    if settings["change_mode"] == "progress_conditioned":
        return (
            "UNMATCHED TIMING", "unmatched",
            "Progress-conditioned timing depends on each agent's trajectory.",
        )
    if not hrl_summary or not flat_summary:
        return "MATCHED PLAN", "", "Same seed and trajectory-independent intervention plan."
    same_start = (
        hrl_summary.get("initial_goal") == flat_summary.get("initial_goal")
        and hrl_summary.get("initial_agent_pos") == flat_summary.get("initial_agent_pos")
        and hrl_summary.get("initial_key_positions") == flat_summary.get("initial_key_positions")
        and hrl_summary.get("initial_goal_rooms") == flat_summary.get("initial_goal_rooms")
    )
    hrl_schedule, flat_schedule = hrl_summary.get("schedule", {}), flat_summary.get("schedule", {})
    same_plan = all(
        hrl_schedule.get(key) == flat_schedule.get(key)
        for key in (
            "scheduled_change_step", "planned_replaced_item",
            "planned_new_goal", "planned_skip_reason",
        )
    )
    if same_start and same_plan:
        planned_skip = hrl_schedule.get("planned_skip_reason")
        if planned_skip:
            return (
                "MATCHED PLAN · SKIPPED", "none",
                f"The environment found no valid intervention: {planned_skip}.",
            )
        hrl_observed = hrl_summary.get("observed_change_step")
        flat_observed = flat_summary.get("observed_change_step")
        if hrl_observed is None and flat_observed is None:
            return (
                "MATCHED PLAN · NOT OBSERVED", "none",
                "Both episodes finished before the planned intervention fired.",
            )
        if hrl_observed != flat_observed:
            return (
                "MATCHED PLAN · DIFFERENT EXPOSURE", "unmatched",
                "The plan matched, but only one trajectory experienced the intervention.",
            )
        return "MATCHED INTERVENTION", "", "Same initial state, seed, and intervention plan."
    return "PAIRING CHECK FAILED", "unmatched", "The two reset manifests were not identical."


def validate_four_target_protocol(summary: dict, agent_label: str) -> None:
    expected_rooms = {"top_left", "top_right", "bottom_left", "bottom_right"}
    goal_rooms = summary.get("initial_goal_rooms", {})
    if set(goal_rooms) != set(GOAL_COLOURS) or set(goal_rooms.values()) != expected_rooms:
        raise RuntimeError(
            f"{agent_label} reset violated the four-target checkpoint protocol: "
            f"expected exactly one target in each room, got {goal_rooms}."
        )


def option_response(frames: list[dict]) -> tuple[str, str, Optional[int], Optional[int]]:
    change_step = first_frame_step(
        frames,
        lambda frame: frame.get("goal_changed")
        and frame.get("option_invalidated_true"),
    )
    if change_step is None:
        return "Not applicable", "No observed change invalidated the active option.", None, None
    switch_step = first_frame_step(
        frames,
        lambda frame: int(frame["step"]) >= change_step
        and frame.get("switch_reason") == "termination_strategy",
    )
    if switch_step is None:
        return "No interruption", "The stale option persisted for the rest of the episode.", change_step, None
    delay = max(0, switch_step - change_step)
    return f"{delay} primitive step{'s' if delay != 1 else ''}", f"Change at {change_step}, interruption at {switch_step}.", change_step, switch_step


def render_agent_details(frame: Optional[dict], agent_kind: str, held: bool = False) -> str:
    if frame is None:
        return '<div class="empty-state" style="min-height:210px"><div><strong>No replay yet</strong>Run a paired episode to compare behavior.</div></div>'
    goal = objective_markup(frame["objective_before"], frame["objective_after"])
    if agent_kind == "hrl":
        reason = str(frame.get("switch_reason", "continue"))
        termination = (
            "Triggered" if reason == "termination_strategy" else
            "Natural completion" if reason == "natural" else "Not triggered"
        )
        new_option = frame.get("option_after", frame.get("option_executed", "—"))
        rows = [
            ("Current objective", goal, ""),
            ("Active option", html.escape(str(frame.get("option_before", "—"))), ""),
            ("Action", html.escape(str(frame.get("action", "—"))), ""),
            ("Mismatch", f'{float(frame.get("mismatch", 0.0)):.3f}', "warn" if float(frame.get("mismatch", 0.0)) > 0 else ""),
            ("Termination", termination, "alert" if reason == "termination_strategy" else "good" if reason == "natural" else ""),
            ("Switch reason", html.escape(reason.replace("_", " ")), ""),
            ("New option", html.escape(str(new_option)), ""),
            ("Decision timing", html.escape(str(frame.get("decision_timing", "—"))), ""),
        ]
    else:
        na = "Not applicable — flat policy replans every step"
        rows = [
            ("Current objective", goal, ""),
            ("Policy", "Direct goal-conditioned control", ""),
            ("Action", html.escape(str(frame.get("action", "—"))), ""),
            ("Option", na, "na"),
            ("Mismatch", na, "na"),
            ("Termination", na, "na"),
            ("Switch reason", na, "na"),
            ("Decision timing", html.escape(str(frame.get("decision_timing", "—"))), ""),
        ]
        if frame.get("conditioned_goal"):
            rows.insert(
                2,
                (
                    "Conditioned target",
                    colour_dot(str(frame["conditioned_goal"])),
                    "",
                ),
            )
    rows_html = "".join(
        f'<div class="detail-row"><div class="detail-label">{label}</div><div class="detail-value {css}">{value}</div></div>'
        for label, value, css in rows
    )
    banners = []
    if frame.get("goal_changed"):
        banners.append('<div class="event-banner">Objective changed on this transition.</div>')
    if agent_kind == "hrl" and frame.get("switch_reason") == "termination_strategy":
        banners.append('<div class="event-banner terminate">The termination strategy interrupted the active option.</div>')
    if frame.get("change_skipped"):
        banners.append(f'<div class="event-banner">Intervention skipped: {html.escape(str(frame["change_skipped"]))}</div>')
    if frame.get("done"):
        banners.append('<div class="event-banner success">Episode finished on this frame.</div>')
    if held:
        banners.append('<div class="event-banner success">Episode finished earlier; final frame held for synchronization.</div>')
    return f'<div class="compact-details">{rows_html}</div>{"".join(banners)}'


def render_timeline(
    maximum: int, selected: int, change_step: Optional[int],
    termination_step: Optional[int], flat_decision_step: Optional[int],
) -> str:
    def position(step: int) -> float:
        return 100.0 * max(1, min(step, maximum)) / max(1, maximum)

    markers = []
    if change_step is not None:
        markers.append(f'<div class="timeline-marker" style="left:{position(change_step):.2f}%"><span>Objective changed · {change_step}</span></div>')
    if termination_step is not None:
        markers.append(f'<div class="timeline-marker termination" style="left:{position(termination_step):.2f}%"><span>HRL termination · {termination_step}</span></div>')
    if flat_decision_step is not None and flat_decision_step <= maximum:
        markers.append(f'<div class="timeline-marker flat" style="left:{position(flat_decision_step):.2f}%"><span>Flat next decision · {flat_decision_step}</span></div>')
    markers.append(f'<div class="timeline-position" style="left:{position(selected):.2f}%"></div>')
    return f'<div class="timeline">{"".join(markers)}</div>'


def render_comparison_trace(
    hrl_rows: Optional[pd.DataFrame], flat_rows: Optional[pd.DataFrame],
    filter_name: str, selected_step: int,
) -> str:
    if hrl_rows is None or flat_rows is None:
        return '<div class="empty-state" style="min-height:150px"><div><strong>No trace yet</strong>Paired episode events will appear here.</div></div>'
    hrl_by_step = {int(row["step"]): row for row in hrl_rows.to_dict("records")}
    flat_by_step = {int(row["step"]): row for row in flat_rows.to_dict("records")}
    steps = sorted(set(hrl_by_step) | set(flat_by_step))
    body = []
    for step in steps:
        hrl_row, flat_row = hrl_by_step.get(step), flat_by_step.get(step)
        reason = str(hrl_row.get("switch_reason", "continue")) if hrl_row else "continue"
        changed = bool((hrl_row or {}).get("goal_changed") or (flat_row or {}).get("goal_changed"))
        finished = bool((hrl_row or {}).get("done") or (flat_row or {}).get("done"))
        switched = reason in {"termination_strategy", "natural"}
        if filter_name == "Events only" and not (changed or finished or switched or (hrl_row or {}).get("change_skipped") or (flat_row or {}).get("change_skipped")):
            continue
        if filter_name == "HRL switches only" and not switched:
            continue
        reference = hrl_row or flat_row or {}
        objective = objective_markup(reference.get("objective_before", "—"), reference.get("objective_after", "—"))
        mismatch = "—" if not hrl_row else f'{float(hrl_row.get("mismatch", 0.0)):.2f}'
        termination = "triggered" if reason == "termination_strategy" else "natural" if reason == "natural" else "—"
        events = []
        if changed:
            events.append("objective changed")
        if reason == "termination_strategy":
            events.append("HRL interrupted option")
        elif reason == "natural":
            events.append("natural completion")
        if finished:
            events.append("episode finished")
        classes = ["selected"] if step == selected_step else []
        if reason == "termination_strategy":
            classes.append("terminated")
        elif reason == "natural":
            classes.append("natural")
        if changed:
            classes.append("change")
        cells = [
            str(step), objective,
            html.escape(str((hrl_row or {}).get("option_before", "finished"))),
            html.escape(str((hrl_row or {}).get("action", "—"))), mismatch,
            termination,
            html.escape(str((flat_row or {}).get("action", "finished"))),
            html.escape(", ".join(events) or "—"),
        ]
        body.append('<tr class="{}">{}</tr>'.format(" ".join(classes), "".join(f"<td>{cell}</td>" for cell in cells)))
    if not body:
        return '<div class="empty-state" style="min-height:150px"><div><strong>No matching events</strong>Choose another trace filter.</div></div>'
    headers = ("Step", "Objective", "HRL option", "HRL action", "Mismatch", "HRL termination", "Flat action", "Event")
    return '<div class="trace-scroll"><table class="trace-table"><thead><tr>' + "".join(f"<th>{header}</th>" for header in headers) + '</tr></thead><tbody>' + "".join(body) + "</tbody></table></div>"


with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">◎</div><div>HRL LAB<small>PAIRED BEHAVIOR EXPLORER</small></div></div>', unsafe_allow_html=True)
    with st.expander("▣  Environment", expanded=True):
        st.markdown(
            '<div class="sidebar-note"><strong>Checkpoint-compatible setup</strong><br>'
            'Single or multi-item goal · four_rooms · 13×13 · four colours · '
            'one target per room.<br><br>'
            'These geometry values stay fixed because changing them would test the '
            'four-target checkpoint outside its training protocol. Episode controls '
            'remain adjustable below.</div>',
            unsafe_allow_html=True,
        )
        task = st.selectbox(
            "Task", ("Single goal", "Multi-item set"), key="pair_task"
        )
        layout = "four_rooms"
        key_placement = "rooms"
        grid_size = 13
        num_keys = 4
        if task == "Single goal":
            max_steps = int(st.slider(
                "Maximum episode steps", 20, 300, 150, 10,
                key="protocol_single_max_steps",
                help="scripts/compare_agents.py uses 150 by default.",
            ))
        else:
            max_steps = int(st.slider(
                "Maximum episode steps", 20, 400, 250, 10,
                key="protocol_multi_max_steps",
                help="scripts/compare_multi_item_agents.py uses 250 by default.",
            ))
        seed = int(st.number_input("Seed", min_value=0, value=42, step=1, key="pair_seed"))
        order_length = min(3, num_keys - 1)
        if task == "Multi-item set":
            order_length = int(st.slider(
                "Items in goal set", 2, num_keys - 1, order_length,
                key="pair_order_length",
                help=(
                    "At least one of the four targets remains outside the set so "
                    "an objective-change replacement is possible."
                ),
            ))
    with st.expander("⌁  Agents", expanded=True):
        primitive_policy = st.selectbox("HRL intra-option policy", ("Trained DQN", "Scripted BFS diagnostic"), key="pair_primitive")
        primitive_checkpoints = checkpoint_choices("primitive_dqns")
        primitive_checkpoint = None
        if primitive_policy == "Trained DQN" and primitive_checkpoints:
            primitive_checkpoint = st.selectbox("HRL primitive checkpoint", primitive_checkpoints, key="pair_primitive_checkpoint")
        flat_choices = flat_checkpoint_choices()
        temporary_flat_available = Path(
            absolute_checkpoint(TEMPORARY_FLAT_CHECKPOINT)
        ).is_file()
        default_flat_checkpoint = (
            flat_choices[0] if flat_choices else
            TEMPORARY_FLAT_CHECKPOINT if temporary_flat_available else ""
        )
        if not st.session_state.get("pair_flat_checkpoint"):
            st.session_state["pair_flat_checkpoint"] = default_flat_checkpoint
        flat_checkpoint = st.text_input(
            "Flat DQN checkpoint",
            placeholder="checkpoints/flat_dqn/flat_policy.pt",
            key="pair_flat_checkpoint",
            help=(
                "The current default is a four-target navigation checkpoint used "
                "temporarily in direct flat-control mode. Replace it with a trained "
                "flat dynamic-goal checkpoint for scientific comparisons."
            ),
        ).strip() or None
        using_temporary_flat = flat_checkpoint == TEMPORARY_FLAT_CHECKPOINT
        if using_temporary_flat:
            st.markdown('<div class="validation">Temporary diagnostic: this is the four-target HRL navigation checkpoint executed as a direct flat controller, not the trained flat research baseline.</div>', unsafe_allow_html=True)
        meta_policy_name, meta_checkpoint = "Direct goal mapping", None
        if task == "Multi-item set":
            meta_policy_name = st.selectbox(
                "HRL high-level policy",
                ("Nearest outstanding diagnostic", "Learned SMDP checkpoint"),
                key="pair_meta_policy",
            )
            if meta_policy_name == "Learned SMDP checkpoint":
                meta_checkpoints = checkpoint_choices("meta_policy")
                if meta_checkpoints:
                    meta_checkpoint = st.selectbox(
                        "Meta-policy checkpoint", meta_checkpoints,
                        key="pair_meta_checkpoint",
                    )
        flat_description = (
            "For a multi-item set, the flat controller reselects the nearest "
            "outstanding target by primitive-action distance on every step."
            if task == "Multi-item set" else
            "The flat controller acts directly on the current external goal every step."
        )
        st.markdown(
            f'<div class="sidebar-note">{flat_description} It has no options or '
            'termination rule.</div>', unsafe_allow_html=True,
        )
    with st.expander("◉  HRL termination", expanded=False):
        strategy = st.selectbox("Termination strategy", STRATEGY_NAMES, index=2, key="pair_strategy")
        detector = "goal_identity"
        mismatch_threshold, fixed_duration = .5, 15
        deliberation_cost, step_penalty, switch_penalty = 2.0, .1, 1.0
        learned_checkpoint = None
        if strategy == "mismatch_threshold":
            detector = st.selectbox("Mismatch detector", DETECTOR_NAMES, key="pair_detector")
            mismatch_threshold = st.slider("Mismatch threshold τ", 0.0, 1.0, .5, .05, key="pair_threshold")
        elif strategy == "fixed_duration":
            fixed_duration = st.slider("Fixed option duration", 1, 100, 15, key="pair_duration")
        elif strategy in {"value_based", "deliberation_cost", "learned"}:
            if strategy != "learned":
                detector = st.selectbox("Mismatch detector", DETECTOR_NAMES, key="pair_detector_value")
            deliberation_cost = st.slider("Deliberation cost ζ", 0.0, 10.0, 2.0, .5, key="pair_cost")
            if strategy == "deliberation_cost":
                step_penalty = st.slider("Adaptive step penalty α", 0.0, 1.0, .1, .05, key="pair_step_penalty")
                switch_penalty = st.slider("Adaptive switch penalty η", 0.0, 5.0, 1.0, .25, key="pair_switch_penalty")
            if strategy == "learned":
                learned_checkpoints = checkpoint_choices("learned_termination")
                if learned_checkpoints:
                    learned_checkpoint = st.selectbox("Learned termination checkpoint", learned_checkpoints, key="pair_learned_checkpoint")
    with st.expander("⚑  Objective change", expanded=True):
        change_mode = st.selectbox("Trigger", ("fixed", "random", "progress_conditioned", "none"), key="pair_change_mode")
        severity, change_step = "conflicting", min(8, max_steps - 1)
        change_window, progress_threshold, decoy_duration = [min(5, max_steps - 2), min(20, max_steps - 1)], .5, 10
        if change_mode != "none":
            if task == "Multi-item set":
                severity = st.selectbox(
                    "Severity", ("conflicting", "compatible", "decoy"),
                    index=1, key="pair_multi_severity",
                    help=(
                        "With four targets and a three-item set, some seeds have no "
                        "replacement satisfying a requested severity. Such changes "
                        "are skipped and reported by the environment."
                    ),
                )
            else:
                severity = st.selectbox(
                    "Severity", ("conflicting", "compatible", "decoy"),
                    key="pair_single_severity",
                )
            if change_mode == "fixed":
                change_step = st.slider(
                    "Fixed change step", 1, max(1, max_steps - 1),
                    min(8, max_steps - 1), key="protocol_change_step_v2",
                    help=(
                        "Step 8 is the UI default so the intervention occurs before "
                        "the seed-42 episode normally reaches its initial goal."
                    ),
                )
            elif change_mode == "random":
                change_window = list(st.slider("Random change window", 1, max(2, max_steps - 1), (min(5, max_steps - 2), min(20, max_steps - 1)), key="pair_change_window"))
            else:
                progress_threshold = st.slider("Progress threshold", 0.0, 1.0, .5, .05, key="pair_progress")
            if severity == "decoy":
                decoy_duration = st.slider("Decoy duration", 1, 50, 10, key="pair_decoy")
        st.markdown('<div class="sidebar-note">Paired fixed/random interventions use the shared initial-agent reference. Progress-conditioned timing remains trajectory-dependent and is labeled unmatched.</div>', unsafe_allow_html=True)
    with st.expander("⚙  Advanced", expanded=False):
        playback_speed = st.select_slider("Replay speed", ("Slow", "Normal", "Fast"), value="Normal", key="pair_speed")
        tie_margin = st.slider(
            "DQN near-tie margin", 0.0, 0.20, 0.05, 0.01,
            key="pair_tie_margin",
            help=(
                "Matches the scientific runners: legal actions within this Q-value "
                "margin of the best action are resolved by a seeded random choice."
            ),
        )
        st.markdown('<div class="sidebar-note">The default 0.05 margin prevents deterministic near-tie cycles while remaining reproducible for a fixed seed.</div>', unsafe_allow_html=True)
        raw_settings_slot = st.empty()


settings = {
    "task": task, "layout": layout, "grid_size": grid_size, "num_keys": num_keys,
    "key_placement": key_placement,
    "order_length": order_length, "max_steps": max_steps, "seed": seed,
    "primitive_policy": primitive_policy, "primitive_checkpoint": primitive_checkpoint,
    "flat_checkpoint": flat_checkpoint, "meta_policy": meta_policy_name,
    "meta_checkpoint": meta_checkpoint, "detector": detector, "strategy": strategy,
    "mismatch_threshold": mismatch_threshold, "fixed_duration": fixed_duration,
    "deliberation_cost": deliberation_cost, "step_penalty": step_penalty,
    "switch_penalty": switch_penalty, "learned_checkpoint": learned_checkpoint,
    "change_mode": change_mode, "severity": severity, "change_step": change_step,
    "change_window": list(change_window), "progress_threshold": progress_threshold,
    "decoy_duration": decoy_duration, "selection_reference": "initial_agent",
    "tie_margin": tie_margin,
}
raw_settings_slot.json(settings, expanded=False)
signature = json.dumps(settings, sort_keys=True)
if st.session_state.get("pair_signature") not in (None, signature):
    for state_key in (
        "pair_hrl_summary", "pair_hrl_rows", "pair_hrl_frames",
        "pair_flat_summary", "pair_flat_rows", "pair_flat_frames", "pair_signature",
    ):
        st.session_state.pop(state_key, None)
    st.session_state["pair_replay_step"] = 1
    st.session_state["pair_is_playing"] = False

problems = []
if primitive_policy == "Trained DQN" and not primitive_checkpoint:
    problems.append("No HRL primitive DQN checkpoint was found.")
if not flat_checkpoint:
    problems.append("No flat DQN checkpoint was found. Train one or enter its path above.")
elif not Path(absolute_checkpoint(flat_checkpoint)).is_file():
    problems.append("The selected flat DQN checkpoint does not exist.")
elif using_temporary_flat and (grid_size != 13 or num_keys != 4):
    problems.append("The temporary flat-control checkpoint requires grid size 13 and four colours.")
if strategy == "learned" and not learned_checkpoint:
    problems.append("Learned termination requires a checkpoint.")
if (
    task == "Multi-item set"
    and meta_policy_name == "Learned SMDP checkpoint"
    and not meta_checkpoint
):
    problems.append("The learned HRL high-level policy requires a meta-policy checkpoint.")
with st.sidebar:
    for problem in problems:
        st.markdown(f'<div class="validation">{html.escape(problem)}</div>', unsafe_allow_html=True)
    if severity == "decoy" and change_mode != "none":
        st.markdown('<div class="validation">Decoy replay is diagnostic under the current environment semantics.</div>', unsafe_allow_html=True)

has_episode = st.session_state.get("pair_signature") == signature
hrl_summary = st.session_state.get("pair_hrl_summary") if has_episode else None
flat_summary = st.session_state.get("pair_flat_summary") if has_episode else None
hrl_frames = st.session_state.get("pair_hrl_frames", []) if has_episode else []
flat_frames = st.session_state.get("pair_flat_frames", []) if has_episode else []
hrl_rows = st.session_state.get("pair_hrl_rows") if has_episode else None
flat_rows = st.session_state.get("pair_flat_rows") if has_episode else None
status_text, status_class, status_help = paired_status(settings, hrl_summary, flat_summary)

header_left, header_status, header_right = st.columns([4.8, 1.25, 1.45], vertical_alignment="center")
with header_left:
    task_title = "Multi-Goal Set" if task == "Multi-item set" else "Single Goal"
    st.markdown(
        f'<div class="page-title">{task_title}: HRL vs Flat Control</div>'
        '<div class="research-question">How quickly should HRL interrupt an '
        'ongoing option without switching unnecessarily?</div>',
        unsafe_allow_html=True,
    )
with header_status:
    st.markdown(f'<div class="match-pill {status_class}" title="{html.escape(status_help)}">{html.escape(status_text)}</div>', unsafe_allow_html=True)
with header_right:
    run_clicked = st.button("Run paired episode", type="primary", icon="▶", disabled=bool(problems), use_container_width=True, key="pair_run")

if run_clicked:
    try:
        with st.spinner("Running matched HRL and flat episodes…"):
            if task == "Single goal":
                new_hrl_summary, new_hrl_rows, new_hrl_frames = run_single_episode(settings)
                new_flat_summary, new_flat_rows, new_flat_frames = run_flat_episode(settings)
            else:
                new_hrl_summary, new_hrl_rows, new_hrl_frames = run_multi_episode(settings)
                new_flat_summary, new_flat_rows, new_flat_frames = (
                    run_flat_multi_episode(settings)
                )
            validate_four_target_protocol(new_hrl_summary, "HRL")
            validate_four_target_protocol(new_flat_summary, "Flat")
        st.session_state.update(
            pair_hrl_summary=new_hrl_summary, pair_hrl_rows=new_hrl_rows,
            pair_hrl_frames=new_hrl_frames, pair_flat_summary=new_flat_summary,
            pair_flat_rows=new_flat_rows, pair_flat_frames=new_flat_frames,
            pair_signature=signature, pair_replay_step=1, pair_is_playing=False,
        )
        st.rerun()
    except Exception as exc:
        st.exception(exc)

scheduled = (hrl_summary or {}).get("schedule", {}).get("scheduled_change_step")
planned_new = (hrl_summary or {}).get("schedule", {}).get("planned_new_goal")
planned_replaced = (hrl_summary or {}).get("schedule", {}).get("planned_replaced_item")
initial_goal = (hrl_summary or {}).get("initial_goal", "—")
if isinstance(initial_goal, (list, tuple)):
    initial_objective_text = ", ".join(str(value) for value in initial_goal)
    objective_text = (
        f"{initial_objective_text} · {planned_replaced} → {planned_new}"
        if planned_replaced and planned_new else initial_objective_text
    )
else:
    objective_text = f"{initial_goal} → {planned_new}" if planned_new else str(initial_goal)
context_values = [
    ("", "Shared episode context", "context-title"),
    (
        "Environment",
        f"{task} · {layout} · {grid_size}×{grid_size} · one key/room",
        "",
    ),
    ("Seed", str(seed), ""), ("Objective", objective_text, ""),
    ("Change step", str(scheduled if scheduled is not None else "trajectory-dependent" if change_mode == "progress_conditioned" else "none"), ""),
    ("Severity", severity if change_mode != "none" else "none", ""),
    ("Pairing", status_text.title(), ""),
]
st.markdown('<div class="context-strip">' + "".join(f'<div class="context-cell"><div class="context-label">{html.escape(label)}</div><div class="context-value {css}">{html.escape(value)}</div></div>' for label, value, css in context_values) + '</div>', unsafe_allow_html=True)

if "pair_replay_step" not in st.session_state:
    st.session_state["pair_replay_step"] = 1
if "pair_is_playing" not in st.session_state:
    st.session_state["pair_is_playing"] = False
interval = {"Slow": 1.0, "Normal": .65, "Fast": .35}[playback_speed]


@st.fragment(run_every=interval if st.session_state.get("pair_is_playing") and (hrl_frames or flat_frames) else None)
def render_paired_workspace() -> None:
    maximum = max(len(hrl_frames), len(flat_frames), 1)
    st.session_state["pair_replay_step"] = max(1, min(int(st.session_state["pair_replay_step"]), maximum))
    if st.session_state.get("pair_is_playing"):
        now = time.monotonic()
        if now - st.session_state.get("pair_playback_tick", 0.0) >= interval:
            if st.session_state["pair_replay_step"] < maximum:
                st.session_state["pair_replay_step"] += 1
            else:
                st.session_state["pair_is_playing"] = False
            st.session_state["pair_playback_tick"] = now
    selected = int(st.session_state["pair_replay_step"])
    hrl_frame = hrl_frames[min(selected, len(hrl_frames)) - 1] if hrl_frames else None
    flat_frame = flat_frames[min(selected, len(flat_frames)) - 1] if flat_frames else None
    hrl_held = bool(hrl_frames and selected > len(hrl_frames))
    flat_held = bool(flat_frames and selected > len(flat_frames))

    hrl_col, flat_col = st.columns(2, gap="small")
    for column, kind, frame, frames, held, key in (
        (hrl_col, "hrl", hrl_frame, hrl_frames, hrl_held, "hrl_agent_card"),
        (flat_col, "flat", flat_frame, flat_frames, flat_held, "flat_agent_card"),
    ):
        with column:
            with st.container(key=key):
                name = "HRL AGENT" if kind == "hrl" else "FLAT AGENT"
                subtitle = (
                    "hierarchical control with options" if kind == "hrl" else
                    "temporary navigation-DQN diagnostic · no options"
                    if using_temporary_flat else "trained goal-conditioned DQN · no options"
                )
                step_class = "finished" if held else ""
                step_label = "Episode finished" if held else f"Step {selected} / {len(frames)}"
                st.markdown(f'<div class="agent-head"><div class="agent-name">{name}<small>{subtitle}</small></div><div class="agent-step {step_class}">{step_label}</div></div>', unsafe_allow_html=True)
                if frame:
                    replay_part, details_part = st.columns([1.2, 1], gap="small")
                    with replay_part:
                        st.markdown(render_grid(frame["state"], comparison=True), unsafe_allow_html=True)
                    with details_part:
                        st.markdown(render_agent_details(frame, kind, held), unsafe_allow_html=True)
                else:
                    st.markdown(render_agent_details(None, kind), unsafe_allow_html=True)

    if hrl_frames or flat_frames:
        with st.container(key="paired_replay_controls"):
            st.markdown('<div class="panel-title"><span>▷</span>Synchronized replay control</div>', unsafe_allow_html=True)
            previous, toggle, next_col = st.columns([1, .18, 1], vertical_alignment="center")
            with previous:
                if st.button("◀  Previous", disabled=selected <= 1, use_container_width=True, key="pair_previous"):
                    st.session_state["pair_replay_step"] -= 1
                    st.session_state["pair_is_playing"] = False
                    st.rerun()
            with toggle:
                if st.button("❚❚" if st.session_state.get("pair_is_playing") else "▶", key="pair_toggle"):
                    if selected >= maximum and not st.session_state.get("pair_is_playing"):
                        st.session_state["pair_replay_step"] = 1
                    st.session_state["pair_is_playing"] = not st.session_state.get("pair_is_playing")
                    st.session_state["pair_playback_tick"] = time.monotonic()
                    st.rerun()
            with next_col:
                if st.button("Next  ▶", disabled=selected >= maximum, use_container_width=True, key="pair_next"):
                    st.session_state["pair_replay_step"] += 1
                    st.session_state["pair_is_playing"] = False
                    st.rerun()
            st.slider("Synchronized replay position", 1, maximum, key="pair_replay_step", label_visibility="collapsed")
            observed_change = first_frame_step(hrl_frames, lambda frame: frame.get("goal_changed"))
            response_value, response_note, invalidating_step, termination_step = option_response(hrl_frames)
            change_marker = invalidating_step or observed_change or scheduled
            flat_decision = change_marker + 1 if change_marker is not None else None
            st.markdown(render_timeline(maximum, selected, change_marker, termination_step, flat_decision), unsafe_allow_html=True)

        strategy_switches = int((hrl_summary or {}).get("strategy_switches", 0))
        natural_switches = int((hrl_summary or {}).get("natural_switches", 0))
        planning_skip = (hrl_summary or {}).get("schedule", {}).get(
            "planned_skip_reason"
        )
        observed = (
            f"Objective changed at step {observed_change}."
            if observed_change else
            f"Objective change skipped: {planning_skip.replace('_', ' ')}."
            if planning_skip else
            "No objective change was observed."
        )
        hrl_outcome = (
            f'HRL: {"success" if hrl_summary.get("success") else "not successful"}, '
            f'{hrl_summary.get("steps")} steps, return {float(hrl_summary.get("return", 0.0)):.2f}'
            if hrl_summary else "HRL: awaiting run"
        )
        flat_outcome = (
            f'Flat: {"success" if flat_summary.get("success") else "not successful"}, '
            f'{flat_summary.get("steps")} steps, return {float(flat_summary.get("return", 0.0)):.2f}'
            if flat_summary else "Flat: awaiting run"
        )
        diagnostic_note = (
            " Temporary flat controller uses the four-target HRL navigation checkpoint."
            if using_temporary_flat else ""
        )
        st.markdown(
            '<div class="behavior-strip">'
            f'<div class="behavior-card"><h4>Current episode</h4><div class="behavior-value">{html.escape(observed)}</div><div class="behavior-note">{html.escape(hrl_outcome)} · {html.escape(flat_outcome)}. Paired behavior, not an aggregate result.{html.escape(diagnostic_note)}</div></div>'
            f'<div class="behavior-card"><h4>Responsiveness</h4><div class="behavior-value response">HRL response delay: {html.escape(response_value)}</div><div class="behavior-note">{html.escape(response_note)} Flat control conditions its next primitive decision directly on the new goal.</div></div>'
            f'<div class="behavior-card"><h4>Stability</h4><div class="behavior-value stable">Strategy switches: {strategy_switches} · Natural completions: {natural_switches}</div><div class="behavior-note">Natural completion is not counted as instability; flat control has no option-switch metric.</div></div>'
            '</div><div class="disclaimer">Behavioral replay — not aggregate evidence</div>',
            unsafe_allow_html=True,
        )

    with st.container(key="trace_card"):
        trace_left, trace_right = st.columns([2, 1.25], vertical_alignment="center")
        with trace_left:
            st.markdown('<div class="panel-title"><span>▤</span>Episode trace · aligned by primitive step</div>', unsafe_allow_html=True)
        with trace_right:
            trace_filter = st.segmented_control("Trace filter", ("All steps", "Events only", "HRL switches only"), default="Events only", label_visibility="collapsed", key="pair_trace_filter")
        st.markdown(render_comparison_trace(hrl_rows, flat_rows, trace_filter or "Events only", selected), unsafe_allow_html=True)


render_paired_workspace()
st.caption("This interface explains one paired replay. Scientific experiments, aggregate responsiveness–stability metrics, and conclusions remain the responsibility of the command-line runners.")
st.stop()


with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">⬡</div><div>HRL LAB<small>TERMINATION EXPLORER</small></div></div>', unsafe_allow_html=True)
    with st.expander("▤  Preset", expanded=False):
        st.selectbox("Configuration preset", ("Research default", "Fast diagnostic", "Custom"), key="cfg_preset", help="A descriptive profile; controls below remain fully editable.")
    with st.expander("⊞  Environment", expanded=True):
        task = st.selectbox("Task", ("Single goal", "Multi-item set"), key="cfg_task")
        layout = st.selectbox("Layout", ("four_rooms", "open"), key="cfg_layout")
        grid_size = st.slider("Grid size", 9, 17, 13, 2, key="cfg_grid")
        num_keys = st.slider("Number of colours", 2, 4, 4, key="cfg_keys")
        max_steps = st.slider("Maximum steps", 20, 300, 150 if task == "Single goal" else 250, 10, key="cfg_max_steps")
        seed = int(st.number_input("Seed", min_value=0, value=42, step=1, key="cfg_seed"))
        order_length = min(3, num_keys - 1)
        if task == "Multi-item set":
            order_length = st.slider("Required items", 1, num_keys - 1, order_length, key="cfg_order")
    with st.expander("⌁  Controller", expanded=False):
        primitive_policy = st.selectbox("Intra-option policy", ("Trained DQN", "Scripted BFS diagnostic"), key="cfg_primitive")
        primitive_checkpoints = checkpoint_choices("primitive_dqns")
        primitive_checkpoint = None
        if primitive_policy == "Trained DQN" and primitive_checkpoints:
            primitive_checkpoint = st.selectbox("Primitive checkpoint", primitive_checkpoints, key="cfg_primitive_checkpoint")
        meta_policy_name, meta_checkpoint = "Direct goal mapping", None
        if task == "Multi-item set":
            meta_policy_name = st.selectbox("High-level policy", ("Learned SMDP checkpoint", "Nearest outstanding diagnostic"), key="cfg_meta")
            meta_checkpoints = checkpoint_choices("meta_policy")
            if meta_policy_name == "Learned SMDP checkpoint" and meta_checkpoints:
                meta_checkpoint = st.selectbox("Meta-policy checkpoint", meta_checkpoints, key="cfg_meta_checkpoint")
    with st.expander("◎  Termination", expanded=False):
        strategy = st.selectbox("Termination strategy", STRATEGY_NAMES, index=3, key="cfg_strategy")
        detector = "goal_identity"
        mismatch_threshold, fixed_duration = .5, 15
        deliberation_cost, step_penalty, switch_penalty = 2.0, .1, 1.0
        learned_checkpoint = None
        if strategy == "mismatch_threshold":
            detector = st.selectbox("Mismatch detector", DETECTOR_NAMES, key="cfg_detector")
            mismatch_threshold = st.slider("Mismatch threshold τ", 0.0, 1.0, .5, .05, key="cfg_threshold")
        elif strategy == "fixed_duration":
            fixed_duration = st.slider("Fixed option duration", 1, 100, 15, key="cfg_duration")
        elif strategy in {"value_based", "deliberation_cost", "learned"}:
            if strategy != "learned":
                detector = st.selectbox("Mismatch detector", DETECTOR_NAMES, key="cfg_detector_value")
            deliberation_cost = st.slider("Deliberation cost ζ", 0.0, 10.0, 2.0, .5, key="cfg_cost")
            if strategy == "deliberation_cost":
                step_penalty = st.slider("Adaptive step penalty α", 0.0, 1.0, .1, .05, key="cfg_step_penalty")
                switch_penalty = st.slider("Adaptive switch penalty η", 0.0, 5.0, 1.0, .25, key="cfg_switch_penalty")
            if strategy == "learned":
                learned_checkpoints = checkpoint_choices("learned_termination")
                if learned_checkpoints:
                    learned_checkpoint = st.selectbox("Learned termination checkpoint", learned_checkpoints, key="cfg_learned_checkpoint")
                st.markdown('<div class="sidebar-note">Learned checkpoints use the goal-identity signal.</div>', unsafe_allow_html=True)
    with st.expander("ϟ  Objective Change", expanded=False):
        change_mode = st.selectbox("Trigger", ("fixed", "random", "progress_conditioned", "none"), key="cfg_change_mode")
        severity, change_step, change_window, progress_threshold, decoy_duration = "conflicting", min(35, max_steps - 1), [min(10, max_steps - 2), min(60, max_steps - 1)], .5, 10
        if change_mode != "none":
            severity = st.selectbox("Severity", ("conflicting", "compatible", "decoy"), key="cfg_severity")
            if change_mode == "fixed":
                change_step = st.slider("Fixed change step", 1, max(1, max_steps - 1), min(35, max_steps - 1), key="cfg_change_step")
            elif change_mode == "random":
                change_window = list(st.slider("Random change window", 1, max(2, max_steps - 1), (min(10, max_steps - 2), min(60, max_steps - 1)), key="cfg_change_window"))
            else:
                progress_threshold = st.slider("Progress threshold", 0.0, 1.0, .5, .05, key="cfg_progress")
            if severity == "decoy":
                decoy_duration = st.slider("Decoy duration", 1, 50, 10, key="cfg_decoy")
    with st.expander("⚙  Advanced", expanded=False):
        playback_speed = st.select_slider("Replay speed", ("Slow", "Normal", "Fast"), value="Normal", key="cfg_speed")
        selection_reference = "current_agent"
        if task == "Single goal":
            selection_reference = st.selectbox("Severity reference", ("current_agent", "initial_agent"), key="cfg_reference")
        st.markdown('<div class="sidebar-note">Single-goal decisions occur before the action; multi-item decisions occur after it. This UI is for explanation and debugging, not scientific aggregation.</div>', unsafe_allow_html=True)
        raw_settings_slot = st.empty()


settings = {
    "task": task, "layout": layout, "grid_size": grid_size, "num_keys": num_keys,
    "order_length": order_length, "max_steps": max_steps, "seed": seed,
    "primitive_policy": primitive_policy, "primitive_checkpoint": primitive_checkpoint,
    "meta_policy": meta_policy_name, "meta_checkpoint": meta_checkpoint,
    "detector": detector, "strategy": strategy, "mismatch_threshold": mismatch_threshold,
    "fixed_duration": fixed_duration, "deliberation_cost": deliberation_cost,
    "step_penalty": step_penalty, "switch_penalty": switch_penalty,
    "learned_checkpoint": learned_checkpoint, "change_mode": change_mode,
    "severity": severity, "change_step": change_step, "change_window": list(change_window),
    "progress_threshold": progress_threshold, "decoy_duration": decoy_duration,
    "selection_reference": selection_reference,
}
raw_settings_slot.json(settings, expanded=False)
signature = json.dumps(settings, sort_keys=True)
if st.session_state.get("episode_signature") not in (None, signature):
    for state_key in ("episode_summary", "episode_rows", "episode_frames", "episode_signature"):
        st.session_state.pop(state_key, None)
    st.session_state["replay_step"] = 1
    st.session_state["is_playing"] = False

problems = []
if primitive_policy == "Trained DQN" and not primitive_checkpoint:
    problems.append("No primitive DQN checkpoint was found.")
if strategy == "learned" and not learned_checkpoint:
    problems.append("Learned termination requires a checkpoint.")
if task == "Multi-item set" and meta_policy_name == "Learned SMDP checkpoint" and not meta_checkpoint:
    problems.append("The learned high-level policy requires a meta-policy checkpoint.")
with st.sidebar:
    for problem in problems:
        st.markdown(f'<div class="validation">{html.escape(problem)}</div>', unsafe_allow_html=True)
    if severity == "decoy" and change_mode != "none":
        st.markdown('<div class="validation">Decoys can currently become reward-bearing; treat this replay as diagnostic.</div>', unsafe_allow_html=True)

header_left, header_right = st.columns([5.7, 1.05], vertical_alignment="center")
with header_left:
    st.markdown('<div class="page-title">Objective-Aware Option Termination</div>', unsafe_allow_html=True)
with header_right:
    run_clicked = st.button("Run episode", type="primary", icon="▶", disabled=bool(problems), use_container_width=True, key="run_episode")

if run_clicked:
    try:
        with st.spinner("Running episode…"):
            summary, rows, frames = run_single_episode(settings) if task == "Single goal" else run_multi_episode(settings)
        st.session_state.update(episode_summary=summary, episode_rows=rows, episode_frames=frames, episode_signature=signature, replay_step=1, is_playing=False)
    except Exception as exc:
        st.exception(exc)

has_episode = st.session_state.get("episode_signature") == signature
summary = st.session_state.get("episode_summary") if has_episode else None
frames = st.session_state.get("episode_frames", []) if has_episode else []
episode_rows = st.session_state.get("episode_rows") if has_episode else None
success = bool(summary and summary["success"])
kpis = [
    ("✓" if success else "○", "Success" if success else "Awaiting run", "Goal reached" if success else "No episode yet", "success" if success else ""),
    ("❕", str(summary["steps"]) if summary else "—", "Steps", ""),
    ("▥", f'{summary["return"]:.2f}' if summary else "—", "Return", ""),
    ("⟳", str(summary["strategy_switches"]) if summary else "—", "Strategy switches", ""),
    ("⚑", str(summary["natural_switches"]) if summary else "—", "Natural completions", ""),
]
st.markdown('<div class="kpi-grid">' + "".join(f'<div class="kpi {css}"><div class="kpi-icon">{icon}</div><div><div class="kpi-value">{value}</div><div class="kpi-label">{label}</div></div></div>' for icon, value, label, css in kpis) + '</div>', unsafe_allow_html=True)
st.segmented_control("Workspace view", ("▷  Replay", "☷  Decision details", "▥  Trace"), default="☷  Decision details", label_visibility="collapsed", key="active_view")

if "replay_step" not in st.session_state:
    st.session_state["replay_step"] = 1
if "is_playing" not in st.session_state:
    st.session_state["is_playing"] = False
interval = {"Slow": 1.0, "Normal": .65, "Fast": .35}[playback_speed]


@st.fragment(run_every=interval if st.session_state.get("is_playing") and frames else None)
def render_workspace() -> None:
    if frames:
        st.session_state["replay_step"] = max(1, min(int(st.session_state["replay_step"]), len(frames)))
        if st.session_state.get("is_playing"):
            now = time.monotonic()
            if now - st.session_state.get("playback_tick", 0.0) >= interval:
                if st.session_state["replay_step"] < len(frames):
                    st.session_state["replay_step"] += 1
                else:
                    st.session_state["is_playing"] = False
                st.session_state["playback_tick"] = now
    selected = int(st.session_state.get("replay_step", 1))
    frame = frames[selected - 1] if frames else None
    replay_col, detail_col = st.columns([1.72, 1.05], gap="small")
    with replay_col:
        with st.container(key="replay_card"):
            st.markdown(f'<div class="panel-head"><div class="panel-title"><span>⊞</span>Episode replay</div><div class="panel-meta">Step {selected} / {len(frames) if frames else "—"}</div></div>', unsafe_allow_html=True)
            if frame:
                st.markdown(render_grid(frame["state"]), unsafe_allow_html=True)
                previous, toggle, next_col = st.columns([1, .42, 1], vertical_alignment="center")
                with previous:
                    if st.button("◀  Previous", disabled=selected <= 1, use_container_width=True, key="replay_previous"):
                        st.session_state["replay_step"] -= 1
                        st.session_state["is_playing"] = False
                        st.rerun()
                with toggle:
                    if st.button("❚❚" if st.session_state.get("is_playing") else "▶", key="replay_toggle", help="Pause replay" if st.session_state.get("is_playing") else "Play replay"):
                        if selected >= len(frames) and not st.session_state.get("is_playing"):
                            st.session_state["replay_step"] = 1
                        st.session_state["is_playing"] = not st.session_state.get("is_playing")
                        st.session_state["playback_tick"] = time.monotonic()
                        st.rerun()
                with next_col:
                    if st.button("Next  ▶", disabled=selected >= len(frames), use_container_width=True, key="replay_next"):
                        st.session_state["replay_step"] += 1
                        st.session_state["is_playing"] = False
                        st.rerun()
                st.slider("Replay position", 1, len(frames), key="replay_step", label_visibility="collapsed")
            else:
                st.markdown('<div class="empty-state"><div><div class="empty-icon">▷</div><strong>Ready for a new episode</strong>Choose a configuration, then run the simulation.</div></div>', unsafe_allow_html=True)
    with detail_col:
        with st.container(key="detail_card"):
            st.markdown(render_details(frame), unsafe_allow_html=True)
    with st.container(key="trace_card"):
        trace_left, trace_right = st.columns([2, 1.2], vertical_alignment="center")
        with trace_left:
            st.markdown('<div class="panel-title"><span>▤</span>Episode trace</div>', unsafe_allow_html=True)
        with trace_right:
            trace_filter = st.segmented_control("Trace filter", ("All steps", "Events only", "Switches only"), default="Switches only", label_visibility="collapsed", key="trace_filter")
        st.markdown(render_trace_table(episode_rows, trace_filter or "Switches only", selected), unsafe_allow_html=True)


render_workspace()
st.stop()


st.markdown(
    '<div class="hero"><h1>Objective-Aware Option Termination</h1>'
    '<p>Current-code episode replay: objective → mismatch M → termination β → option.</p></div>',
    unsafe_allow_html=True,
)
st.info(
    "This UI is for explanation and debugging. It does not replace the experiment runners "
    "or establish scientific results. Known validity issues are documented in hrl_report_findings.md."
)

with st.sidebar:
    st.header("Episode configuration")
    task = st.selectbox("Task", ("Single goal", "Multi-item set"))
    layout = st.selectbox("Layout", ("four_rooms", "open"))
    grid_size = st.slider("Grid size", 9, 17, 13, 2)
    num_keys = st.slider("Number of colours", 2, 4, 4)
    max_steps = st.slider("Maximum steps", 20, 300, 150 if task == "Single goal" else 250, 10)
    seed = int(st.number_input("Seed", min_value=0, value=42, step=1))
    order_length = min(3, num_keys - 1)
    if task == "Multi-item set":
        order_length = st.slider("Required items", 1, num_keys - 1, order_length)

    st.subheader("Control")
    primitive_policy = st.selectbox(
        "Intra-option policy", ("Trained DQN", "Scripted BFS diagnostic")
    )
    primitive_checkpoints = checkpoint_choices("primitive_dqns")
    primitive_checkpoint = None
    if primitive_policy == "Trained DQN":
        primitive_checkpoint = st.selectbox(
            "Primitive checkpoint", primitive_checkpoints,
            disabled=not primitive_checkpoints,
        ) if primitive_checkpoints else None

    meta_policy_name, meta_checkpoint = "Direct goal mapping", None
    if task == "Multi-item set":
        meta_policy_name = st.selectbox(
            "High-level policy", ("Learned SMDP checkpoint", "Nearest outstanding diagnostic")
        )
        meta_checkpoints = checkpoint_choices("meta_policy")
        if meta_policy_name == "Learned SMDP checkpoint":
            meta_checkpoint = st.selectbox(
                "Meta-policy checkpoint", meta_checkpoints, disabled=not meta_checkpoints
            ) if meta_checkpoints else None

    st.subheader("Mismatch and termination")
    strategy = st.selectbox("Termination strategy", STRATEGY_NAMES)
    detector_options = ("goal_identity",) if strategy == "learned" else DETECTOR_NAMES
    detector = st.selectbox(
        "Mismatch detector",
        detector_options,
        help=(
            "The bundled learned termination models were trained with goal identity."
            if strategy == "learned" else None
        ),
    )
    mismatch_threshold = st.slider("Mismatch threshold τ", 0.0, 1.0, 0.5, 0.05)
    fixed_duration = st.slider("Fixed option duration", 1, 100, 15)
    deliberation_cost = st.slider("Deliberation cost ζ", 0.0, 10.0, 2.0, 0.5)
    step_penalty = st.slider("Adaptive step penalty α", 0.0, 1.0, 0.1, 0.05)
    switch_penalty = st.slider("Adaptive switch penalty η", 0.0, 5.0, 1.0, 0.25)
    learned_checkpoint = None
    learned_checkpoints = checkpoint_choices("learned_termination")
    if strategy == "learned":
        learned_checkpoint = st.selectbox(
            "Learned termination checkpoint", learned_checkpoints,
            disabled=not learned_checkpoints,
        ) if learned_checkpoints else None
        st.caption(
            "Checkpoint caveat: the current loader restores weights and advantage type, "
            "but does not restore every saved semantic field such as deliberation cost."
        )

    st.subheader("Objective change")
    change_mode = st.selectbox("Trigger", ("fixed", "random", "progress_conditioned", "none"))
    severity = st.selectbox("Severity", ("conflicting", "compatible", "decoy"))
    change_step = st.slider("Fixed change step", 1, max(1, max_steps - 1), min(35, max_steps - 1))
    change_window = st.slider(
        "Random change window", 1, max(2, max_steps - 1),
        (min(10, max_steps - 2), min(60, max_steps - 1)),
    )
    progress_threshold = st.slider("Progress threshold", 0.0, 1.0, 0.5, 0.05)
    decoy_duration = st.slider("Decoy duration", 1, 50, 10)
    selection_reference = "current_agent"
    if task == "Single goal":
        selection_reference = st.selectbox(
            "Severity selection reference", ("current_agent", "initial_agent")
        )


settings = {
    "task": task, "layout": layout, "grid_size": grid_size, "num_keys": num_keys,
    "order_length": order_length, "max_steps": max_steps, "seed": seed,
    "primitive_policy": primitive_policy, "primitive_checkpoint": primitive_checkpoint,
    "meta_policy": meta_policy_name, "meta_checkpoint": meta_checkpoint,
    "detector": detector, "strategy": strategy,
    "mismatch_threshold": mismatch_threshold, "fixed_duration": fixed_duration,
    "deliberation_cost": deliberation_cost, "step_penalty": step_penalty,
    "switch_penalty": switch_penalty, "learned_checkpoint": learned_checkpoint,
    "change_mode": change_mode, "severity": severity, "change_step": change_step,
    "change_window": list(change_window), "progress_threshold": progress_threshold,
    "decoy_duration": decoy_duration, "selection_reference": selection_reference,
}
signature = json.dumps(settings, sort_keys=True)
if st.session_state.get("episode_signature") not in (None, signature):
    for key in ("episode_summary", "episode_rows", "episode_frames", "episode_signature"):
        st.session_state.pop(key, None)

problems = []
if primitive_policy == "Trained DQN" and not primitive_checkpoint:
    problems.append("No primitive DQN checkpoint was found.")
if strategy == "learned" and not learned_checkpoint:
    problems.append("Learned termination requires a checkpoint.")
if task == "Multi-item set" and meta_policy_name == "Learned SMDP checkpoint" and not meta_checkpoint:
    problems.append("The learned high-level policy requires a meta-policy checkpoint.")
if severity == "decoy" and change_mode != "none":
    st.warning(
        "Current-code caveat: a decoy is temporarily reward-bearing and can terminate an "
        "episode. Do not interpret this replay as a validated false-positive condition."
    )
for problem in problems:
    st.error(problem)

left, right = st.columns([1, 1])
with left:
    st.subheader("Actual configuration")
    st.json(settings, expanded=False)
with right:
    st.subheader("Execution semantics")
    if task == "Single goal":
        st.write("Termination is evaluated **before** each primitive action, matching `ExperimentRunner`.")
    else:
        st.write("Termination is evaluated **after** each primitive transition, matching the multi-item benchmark.")
    st.write(f"Low-level controller: **{primitive_policy}**")
    st.write(f"High-level controller: **{meta_policy_name}**")

if st.button("Run one replay episode", type="primary", disabled=bool(problems)):
    try:
        with st.spinner("Running episode..."):
            if task == "Single goal":
                summary, rows, frames = run_single_episode(settings)
            else:
                summary, rows, frames = run_multi_episode(settings)
        st.session_state["episode_summary"] = summary
        st.session_state["episode_rows"] = rows
        st.session_state["episode_frames"] = frames
        st.session_state["episode_signature"] = signature
    except Exception as exc:
        st.exception(exc)

if st.session_state.get("episode_signature") == signature:
    summary = st.session_state["episode_summary"]
    rows = st.session_state["episode_rows"]
    frames = st.session_state["episode_frames"]
    st.subheader("Episode summary")
    columns = st.columns(5)
    columns[0].metric("Success", str(summary["success"]))
    columns[1].metric("Steps", summary["steps"])
    columns[2].metric("Environment return", summary["return"])
    columns[3].metric("Strategy switches", summary["strategy_switches"])
    columns[4].metric("Natural completions", summary["natural_switches"])

    if frames:
        selected = st.slider("Replay executed step", 1, len(frames), 1)
        frame = frames[selected - 1]
        grid_col, detail_col = st.columns([1.2, 1])
        with grid_col:
            st.markdown(render_grid(frame["state"]), unsafe_allow_html=True)
            carrying = frame["state"].get("carrying")
            st.caption(f"Carrying: {carrying or 'nothing'}")
        with detail_col:
            st.markdown(f"### Executed step {frame['step']}")
            st.write(f"Decision timing: **{frame['decision_timing']}**")
            st.write(f"Objective: `{frame['objective_before']}` → `{frame['objective_after']}`")
            st.write(f"Option before: `{frame['option_before']}`")
            st.write(f"Action: **{frame['action']}**, reward: **{frame['reward']:.2f}**")
            st.write(f"Selected mismatch: **{frame['mismatch']:.3f}**")
            st.write(f"Switch result: **{frame['switch_reason']}**")
            if frame.get("change_severity"):
                st.success(f"Objective change: {frame['change_severity']}")
            if frame.get("change_skipped"):
                st.warning(f"Change skipped: {frame['change_skipped']}")
            if frame.get("wrong_pickup"):
                st.warning(f"Rejected pickup: {frame['wrong_pickup']}")
            st.markdown("#### All detector scores")
            st.dataframe(
                pd.DataFrame(
                    {"detector": list(frame["scores"]), "score": list(frame["scores"].values())}
                ),
                hide_index=True,
                use_container_width=True,
            )
    st.subheader("Episode trace")
    st.dataframe(rows, hide_index=True, use_container_width=True)
else:
    st.caption("Run an episode to create a replay. Changing any control clears the previous replay.")
