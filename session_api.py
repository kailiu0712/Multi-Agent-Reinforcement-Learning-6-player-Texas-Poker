"""REST API for server-side poker game sessions.

Endpoints (all under /api/session):
  POST /api/session/new                   create session + deal first hand
  POST /api/session/{id}/action           human takes action 0-4
  POST /api/session/{id}/new_hand         start next hand (keeps chip totals)
  GET  /api/session/{id}/state            current game state (polling / render)

State schema returned by every endpoint:
  session_id, hand_number, street,
  hole_cards        list[str]           player_0's cards, e.g. ["AS","KD"]
  community_cards   list[str]           0-5 revealed board cards
  pot               float
  stacks            dict[str,float]     chip counts per player
  bets              dict[str,float]     chips committed this street
  opp_styles        dict[str,str]       player_1..5 style labels
  legal_actions     list[bool]          5-element mask [fold,call,r1/2,rpot,ai]
  game_over         bool
  showdown          bool
  winner            str|null
  opponent_cards    dict[str,list[str]] revealed at showdown/end
  opp_folded        dict[str,bool]
  action_log        list[str]           current hand log lines
  waiting_for_human bool
"""
import time
import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from poker_ui import (
    GameSession, NUM_PLAYERS, ALL_STYLES,
    STARTING_CHIPS, STYLE_LABEL,
)

# ── Session store ─────────────────────────────────────────────────────────────

_sessions: dict[str, dict] = {}
_SESSION_TTL = 3600  # 1 hour


def _evict():
    now = time.time()
    stale = [k for k, v in _sessions.items() if now - v["ts"] > _SESSION_TTL]
    for k in stale:
        del _sessions[k]


def _get_gs(session_id: str) -> GameSession:
    entry = _sessions.get(session_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found or expired")
    entry["ts"] = time.time()
    return entry["gs"]


# ── State serialisation ───────────────────────────────────────────────────────

def _state(gs: GameSession, session_id: str) -> dict:
    return {
        "session_id":      session_id,
        "hand_number":     gs.hand_number,
        "street":          gs.street,
        "hole_cards":      list(gs.hero_hole),
        "community_cards": list(gs.community),
        "pot":             float(gs.pot),
        "stacks":          {k: float(v) for k, v in gs.balance.items()},
        "bets":            {k: float(v) for k, v in gs.bets.items()},
        "opp_styles":      {
            f"player_{i+1}": STYLE_LABEL.get(gs.opp_styles[i], gs.opp_styles[i])
            for i in range(len(gs.opp_styles))
        },
        "legal_actions":   gs.legal_mask(),         # list[bool], length 5
        "game_over":       gs.hand_done,
        "showdown":        gs.showdown,
        "winner":          gs.winner_text if gs.hand_done else None,
        "opponent_cards":  {
            name: list(cards)
            for name, cards in gs.opp_hole.items() if cards
        },
        "opp_folded":      dict(gs.opp_folded),
        "action_log":      list(gs.hand_log),
        "waiting_for_human": (
            not gs.hand_done and gs.actor == gs.human
        ),
    }


# ── Request models ────────────────────────────────────────────────────────────

class NewSessionRequest(BaseModel):
    opp_styles: Optional[list[str]] = None   # exactly 5; defaults to a mixed table
    starting_chips: Optional[int] = None
    seed: Optional[int] = None


class ActionRequest(BaseModel):
    action: int   # 0=Fold  1=Check/Call  2=Raise½Pot  3=RaisePot  4=All-In


class NewHandRequest(BaseModel):
    seed: Optional[int] = None


# ── Router ────────────────────────────────────────────────────────────────────

router = APIRouter(prefix="/api/session", tags=["session"])

_DEFAULT_STYLES = ["aggressive", "solid_reg", "loose_passive", "nit_reg", "calling_station"]


@router.post("/new")
def new_session(req: NewSessionRequest = NewSessionRequest()):
    """Create a new game session and deal the first hand."""
    _evict()
    styles = req.opp_styles or _DEFAULT_STYLES
    if len(styles) != NUM_PLAYERS - 1:
        raise HTTPException(
            status_code=400,
            detail=f"opp_styles must have exactly {NUM_PLAYERS - 1} entries; got {len(styles)}",
        )
    invalid = [s for s in styles if s not in ALL_STYLES]
    if invalid:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown style(s): {invalid}. Valid: {ALL_STYLES}",
        )

    chips = req.starting_chips if req.starting_chips is not None else STARTING_CHIPS
    gs = GameSession(opp_styles=styles, starting_chips=chips)
    gs.start_hand(seed=req.seed)

    sid = str(uuid.uuid4())
    _sessions[sid] = {"gs": gs, "ts": time.time()}
    return _state(gs, sid)


@router.post("/{session_id}/action")
def take_action(session_id: str, req: ActionRequest):
    """Process a human action (0=Fold … 4=All-In)."""
    gs = _get_gs(session_id)
    if gs.hand_done:
        raise HTTPException(status_code=400, detail="Hand is over — call /new_hand first")
    if not 0 <= req.action <= 4:
        raise HTTPException(status_code=400, detail=f"action must be 0-4, got {req.action}")
    gs.human_act(req.action)
    return _state(gs, session_id)


@router.post("/{session_id}/new_hand")
def new_hand(session_id: str, req: NewHandRequest = NewHandRequest()):
    """Start the next hand, keeping running chip totals."""
    gs = _get_gs(session_id)
    gs.start_hand(seed=req.seed)
    return _state(gs, session_id)


@router.get("/{session_id}/state")
def get_state(session_id: str):
    """Return the current game state without advancing it."""
    return _state(_get_gs(session_id), session_id)
