"""LLM-based negotiators for the negmas framework."""

from __future__ import annotations

import json
import os
import re
import textwrap
import time
import warnings
from abc import ABC
from typing import Any

from negmas import Agent, Controller, Preferences
from negmas.common import PreferencesChange
from negmas.gb import GBState
from negmas.inout import serialize
from negmas.outcomes import Outcome
from negmas.preferences import BaseUtilityFunction
from negmas.sao import ResponseType, SAOResponse, SAOState
from negmas.sao.negotiators.base import SAOCallNegotiator
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from negmas_llm.common import (
    apply_effort,
    apply_max_tokens,
    apply_seed,
    apply_temperature,
    litellm_model_string,
    resolve_max_words,
    resolve_ollama_api_base,
    word_limit_instruction,
)
from negmas_llm.config import (
    DEFAULT_PROVIDER,
    effective_llm_config,
    resolve_llm_config,
)
from negmas_llm.summarize import maybe_summarize
from negmas_llm.tags import describe_reserved_value
from negmas_llm.tags import process_prompt as _process_prompt
from negmas_llm.token_usage import TokenUsage
from negmas_llm.ufun_tools import run_llm_call

__all__ = [
    "LLMNegotiator",
    # Cloud providers
    "OpenAINegotiator",
    "AnthropicNegotiator",
    "GeminiNegotiator",
    "CohereNegotiator",
    "MistralNegotiator",
    "GroqNegotiator",
    "TogetherAINegotiator",
    "AzureOpenAINegotiator",
    "AWSBedrockNegotiator",
    "GitHubCopilotNegotiator",
    # Local/open-source
    "OllamaNegotiator",
    "VLLMNegotiator",
    "LMStudioNegotiator",
    "TextGenWebUINegotiator",
    "HuggingFaceNegotiator",
    "OpenRouterNegotiator",
    "DeepSeekNegotiator",
    "DashScopeNegotiator",
]


def _dedent(text: str) -> str:
    """Dedent a multi-line string, stripping the first line if empty.

    This allows triple-quoted strings to be written with proper indentation:

        message = _dedent('''
            First line here
            Second line here
        ''')

    Results in:
        "First line here\\nSecond line here\\n"

    Args:
        text: The text to dedent.

    Returns:
        The dedented text with consistent indentation removed.
    """
    # Remove leading newline if present (from ''' starting on its own line)
    if text.startswith("\n"):
        text = text[1:]
    return textwrap.dedent(text)


# =============================================================================
# Docstrings from negmas for LLM context
# =============================================================================

_SAONMI_DOCSTRING = _dedent("""
    NMI fields:
        n_steps: max steps (None = unlimited)
        time_limit: max seconds (None = unlimited)
        n_outcomes: total outcomes
        n_negotiators: participants
        end_on_no_response: end if any negotiator returns None
        one_offer_per_step: only one acts per step
        offering_is_accepting: echoing an offer accepts it
    """)

_SAOSTATE_DOCSTRING = _dedent("""
    State fields:
        step: current step (0-indexed)
        relative_time: progress 0.0..1.0
        running: still active
        current_offer: offer on the table (or None)
        current_proposer: who made it
        n_acceptances: acceptances of current offer
        broken: ended abnormally
        timedout: exceeded time limit
        agreement: final agreed outcome (if any)
    """)

_UFUN_DOCSTRING = _dedent("""
    Your utility = sum of contributions for each issue value.
    reserved_value is the utility you receive if this negotiation ends with
    NO agreement -- your payoff for walking away or for running out of time.
    It is your break-even point, not an arbitrary limit:
        an agreement worth <= reserved_value pays you less than no deal
        so never accept offers with utility <= reserved_value
        and never propose offers with utility <= reserved_value
        walk away if no agreement above reserved_value is reachable --
            walking away still pays you reserved_value, a bad deal pays less
    """)

# =============================================================================
# Default Prompts (can be overridden via constructor or properties)
# =============================================================================

DEFAULT_SYSTEM_PROMPT = _dedent("""
    You are an expert negotiator. Maximize your utility while reaching
    agreements when possible.

    Your reserved_value is the utility you get if there is NO agreement, so a
    deal below it is worse for you than walking away.

    Strategy:
        1. Open strong: first offer = your highest-utility outcome.
        2. Concede slowly; pace yourself with relative_time and opponent moves.
        3. Never accept or propose offers with utility <= reserved_value --
           no agreement pays you reserved_value, such a deal pays less.
        4. As deadline approaches you may concede more, but never below
           reserved_value; running out of time still pays you reserved_value.
        5. Do not reveal your reserved_value or utility details.

    Respond strictly in the requested JSON format.
    """)

DEFAULT_PREFERENCES_PROMPT = _dedent("""
    Here is the negotiation setup.

    Mechanism information follows.
    {nmi_docstring}
    {{{{nmi:text}}}}

    The outcome space follows.
    {{{{outcome-space:json}}}}

    Your utility function and your reserved value follow.
    {ufun_docstring}
    {{{{utility-function:text}}}}

    {{{{opponent-utility-function:text}}}}
    {{{{annotation:json}}}}
    {{{{private-annotation:json}}}}
    """).format(nmi_docstring=_SAONMI_DOCSTRING, ufun_docstring=_UFUN_DOCSTRING)

DEFAULT_PREFERENCES_CHANGED_PROMPT = _dedent("""
    Your preferences have changed ({change_types}).

    Mechanism information follows.
    {nmi_docstring}
    {{{{nmi:text}}}}

    The outcome space follows.
    {{{{outcome-space:json}}}}

    Your utility function and your reserved value follow.
    {ufun_docstring}
    {{{{utility-function:text}}}}

    {{{{opponent-utility-function:text}}}}
    {{{{annotation:json}}}}
    {{{{private-annotation:json}}}}
    """).format(
    nmi_docstring=_SAONMI_DOCSTRING,
    ufun_docstring=_UFUN_DOCSTRING,
    change_types="{change_types}",
)

DEFAULT_NEGOTIATION_START_PROMPT = _dedent("""
    The negotiation has started. Each round, choose one of ACCEPT,
    REJECT (with a counter-offer), or END.

    Follow these rules.
        1. Your first offer is your best (highest-utility) outcome.
        2. Concede slowly based on relative_time and the opponent's pace.
        3. Never accept offers with utility at or below your reserved value --
           your reserved value is what you get if there is no agreement, so
           such a deal leaves you worse off than not agreeing at all.
        4. Never propose offers with utility at or below your reserved value.
        5. END if no acceptable deal exists; ending pays you your reserved
           value, which beats a bad agreement.

    Respond with JSON only, in this shape.
    ```json
    {
        "response_type": "accept" | "reject" | "end",
        "outcome": [value1, value2, ...] | null,
        "text": "optional message sent to opponent",
        "reasoning": "optional, not sent to opponent"
    }
    ```

    Notes.
        1. "accept" requires an offer on the table.
        2. "reject" requires a counter-offer in "outcome".
        3. With no offer on the table you must propose (use "reject" plus outcome).
        4. You must always take an action; you cannot wait.
    """)

DEFAULT_ROUND_PROMPT = _dedent("""
    Round {step}.

    Step is {step}. Time is {relative_time:.1%}. Running is {running}.

    {offer_info}

    Your decision (JSON):
    """)

# =============================================================================
# Structured Output Schema for LLM Responses
# =============================================================================

# JSON Schema for negotiation response (used with structured outputs)
_NEGOTIATION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "negotiation_response",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "response_type": {
                    "type": "string",
                    "enum": ["accept", "reject", "end"],
                    "description": "The negotiation action to take",
                },
                "outcome": {
                    "type": ["array", "null"],
                    "items": {},
                    "description": "Counter-offer as list of values, or null",
                },
                "text": {
                    "type": ["string", "null"],
                    "description": "Message to send to the opponent",
                },
                "reasoning": {
                    "type": ["string", "null"],
                    "description": "Your decision explanation (not sent to opponent)",
                },
            },
            "required": ["response_type", "outcome", "text"],
            "additionalProperties": False,
        },
    },
}

# Providers that support structured outputs (JSON mode with schema)
# These providers guarantee valid JSON matching the schema
_STRUCTURED_OUTPUT_PROVIDERS: frozenset[str] = frozenset(
    {
        "openai",
        "azure",
        "gemini",
        "anthropic",
    }
)

# Headers required for GitHub Copilot (simulates IDE client)
_GITHUB_COPILOT_HEADERS: dict[str, str] = {
    "editor-version": "vscode/1.85.1",
    "editor-plugin-version": "copilot/1.155.0",
    "user-agent": "GithubCopilot/1.155.0",
}

# Providers that support basic JSON mode (valid JSON, but no schema guarantee)
_JSON_MODE_PROVIDERS: frozenset[str] = frozenset(
    {
        "openai",
        "azure",
        "gemini",
        "anthropic",
        "mistral",
        "groq",
        "ollama",
        "deepseek",
        "together_ai",
        "cohere",
    }
)


def _supports_structured_output(provider: str) -> bool:
    """Check if a provider supports structured output with JSON schema."""
    return provider.lower() in _STRUCTURED_OUTPUT_PROVIDERS


def _supports_json_mode(provider: str) -> bool:
    """Check if a provider supports basic JSON mode."""
    return provider.lower() in _JSON_MODE_PROVIDERS


class LLMNegotiator(SAOCallNegotiator, ABC):
    """A negotiator that uses an LLM for decision-making.

    This negotiator delegates the negotiation strategy to a Large Language Model.
    Each negotiation is treated as a conversation with the LLM:

    1. on_preferences_changed: Informs LLM of outcome space, utility functions
    2. on_negotiation_start: Signals negotiation is starting
    3. __call__: For each round, sends state and asks for decision + counter-offer

    The LLM returns structured responses with:
    - response_type: accept/reject/end
    - outcome: Counter-offer if rejecting
    - text: Optional persuasion text for the opponent

    Provider, model, and the other LLM settings are resolved in one place (see
    ``negmas_llm.config``): an explicit argument here wins, otherwise the value
    comes from ``NEGMAS_LLM_<ClassName>_<VAR>`` (per negotiator type), then
    ``NEGMAS_LLM_<VAR>`` (global), then the built-in default. This makes it easy
    to switch models for a whole experiment — or just one negotiator type — from
    the environment. Parts of a negotiator can also request a named *model type*
    (tier) per call via ``_call_llm(..., model_type="fast")``, which reads the
    same variables with the uppercased tier appended (``NEGMAS_LLM_MODEL_FAST``).
    See ``docs/guide/environment-variables.md``.

    Args:
        provider: The LLM provider (e.g., "openai", "anthropic", "ollama").
            None (default) resolves from the environment/defaults.
        model: The model name (e.g., "gpt-4", "claude-3-opus"). None (default)
            resolves from the environment/defaults.
        effort: Reasoning effort (e.g. "low"/"medium"/"high") sent verbatim as
            ``reasoning_effort``. None (default) omits it unless resolved from the
            environment. Pair with a reasoning-capable model.
        api_key: API key for the provider (if required).
        api_base: Base URL for the API (useful for local deployments).
        temperature: Sampling temperature for the LLM. None (default) selects a
            model-appropriate value (0.7 for most models; omitted entirely for
            OpenAI reasoning models, which reject non-default temperatures).
        max_tokens: Maximum tokens in the LLM response. None (default) selects a
            model-appropriate budget: 1024 for classic instruct models, larger
            for reasoning/thinking models whose hidden deliberation counts
            against the same budget (otherwise they can return empty content).
        use_structured_output: If True (default), use structured output/JSON mode
            when the provider supports it. This guarantees valid JSON responses.
            Set to False to disable and rely on prompt-based JSON extraction.
        use_ufun_tools: If True, offer the LLM function tools that compute its
            own utility function in-process (evaluate an outcome, min/max,
            best/worst, and the inverter operations some/all/one_in/best_in/
            worst_in -- see :mod:`negmas_llm.ufun_tools`), instead of leaving
            it to estimate utilities from the prompt. Default is True: an LLM
            reasoning about its own utility function from the serialized
            prompt alone is prone to misreading it (e.g. defaulting to a
            "larger number is better" prior on an ordinal-looking issue whose
            mapping actually runs the other way), and the tool gives it a way
            to check instead of guess. Set False for a provider/model that
            does not handle tool-calling reliably; note that enabling it
            forces JSON-schema structured output off for this negotiator
            (tool-calling and a strict ``response_format`` cannot be combined
            in the same request; the existing regex-based JSON extraction in
            :meth:`_parse_llm_response` is used instead). Each round the tool
            calls happen fresh (they are not added to the stored conversation
            history), so the LLM re-derives utilities every time it is asked
            to decide.
        summarize_every: Once ``_conversation_history`` holds more than this
            many exchanges (a round count -- one user/assistant pair per
            round), everything older than the most recent ``summarize_keep``
            exchanges is collapsed into one LLM-generated summary message.
            Re-fires as the conversation grows past the threshold again, so
            this is a recurring cadence bounding the conversation's size, not
            a one-time cutoff. ``None`` (default) disables this trigger.
            Never wall-clock time; see also ``summarize_over_chars`` for a
            size-based trigger instead of (or alongside) this round-count
            one. See :func:`negmas_llm.summarize.maybe_summarize`.
        summarize_keep: How many of the most recent exchanges stay verbatim
            (never summarized) each time summarization runs, regardless of
            which trigger fired.
        summarize_over_chars: Alternative/additional trigger to
            ``summarize_every``: once ``_conversation_history``'s total
            character length (across every message) exceeds this many
            characters, summarization runs -- a token-free proxy for prompt
            size. ``None`` (default) disables this trigger. Either trigger
            firing is enough to summarize.
        include_reasoning: If True, include the LLM's reasoning in the response
            data sent to the partner. Default is False (reasoning is not shared).
        raise_on_parsing_error: If True, raise a ValueError when the LLM returns
            an invalid outcome (e.g., None values or values not in outcome space).
            If False (default), log a warning and set the outcome to None
            (making it an information-only message).
        verbose: If True, print LLM prompts and responses to stdout. Useful for
            debugging and understanding the LLM's decision-making process.
            Default is False.
        system_prompt: Custom system prompt for the LLM conversation. Supports
            tags like {{outcome-space}}, {{utility-function}}, etc.
        preferences_prompt: Custom prompt sent when preferences are first set.
            Supports tags. Use {nmi_docstring} and {ufun_docstring} placeholders.
        preferences_changed_prompt: Custom prompt sent when preferences change.
            Supports tags. Use {change_types} placeholder for change information.
        negotiation_start_prompt: Custom prompt sent when negotiation starts.
            Supports tags.
        round_prompt: Custom prompt sent each round. Supports tags.
            Use {step}, {relative_time}, {running}, {offer_info} placeholders.
        llm_kwargs: Additional keyword arguments passed to litellm.completion.
        preferences: The preferences of the negotiator.
        ufun: The utility function (overrides preferences if given).
        name: Negotiator name.
        parent: Parent Controller if any.
        owner: The Agent that owns the negotiator.
        id: Unique ID for the negotiator.
        type_name: Type name string.
        can_propose: Whether the negotiator can propose offers.
        **kwargs: Additional arguments passed to SAOCallNegotiator.
    """

    #: Built-in fallback provider for this class (used only when neither an
    #: explicit argument nor an environment variable selects one). Provider-named
    #: subclasses set this together with ``LOCK_PROVIDER``.
    DEFAULT_PROVIDER: str | None = None
    #: Built-in fallback model for this class. ``None`` defers to the
    #: per-provider default table in :mod:`negmas_llm.common`.
    DEFAULT_MODEL: str | None = None
    #: When True the global ``NEGMAS_LLM_PROVIDER`` is ignored for this class
    #: (its provider is part of its identity). Per-type overrides still apply.
    LOCK_PROVIDER: bool = False

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        *,
        effort: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_words: int | None = None,
        timeout: float | int | None = None,
        num_retries: int | None = None,
        use_structured_output: bool = True,
        use_ufun_tools: bool = True,
        summarize_every: int | None = None,
        summarize_keep: int = 3,
        summarize_over_chars: int | None = None,
        include_reasoning: bool = False,
        raise_on_parsing_error: bool = False,
        verbose: bool = False,
        system_prompt: str | None = None,
        preferences_prompt: str | None = None,
        preferences_changed_prompt: str | None = None,
        negotiation_start_prompt: str | None = None,
        round_prompt: str | None = None,
        llm_kwargs: dict[str, Any] | None = None,
        preferences: Preferences | None = None,
        ufun: BaseUtilityFunction | None = None,
        name: str | None = None,
        parent: Controller | None = None,
        owner: Agent | None = None,
        id: str | None = None,
        type_name: str | None = None,
        can_propose: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            preferences=preferences,
            ufun=ufun,
            name=name,
            parent=parent,
            owner=owner,
            id=id,
            type_name=type_name,
            can_propose=can_propose,
            **kwargs,
        )
        # Single source of truth: resolve provider/model/etc. from the explicit
        # arguments, per-type and global environment variables, and this class's
        # built-in fallbacks. See negmas_llm.config for the precedence rules.
        resolved = resolve_llm_config(
            type(self).__name__,
            provider=provider,
            model=model,
            effort=effort,
            api_key=api_key,
            api_base=api_base,
            temperature=temperature,
            max_tokens=max_tokens,
            max_words=max_words,
            timeout=timeout,
            num_retries=num_retries,
            default_provider=self.DEFAULT_PROVIDER or DEFAULT_PROVIDER,
            default_model=self.DEFAULT_MODEL,
            lock_provider=self.LOCK_PROVIDER,
        )
        self.provider = resolved.provider
        self.model = resolved.model
        self.effort = resolved.effort
        self.api_key = resolved.api_key
        self.api_base = resolved.api_base
        self.temperature = resolved.temperature
        self.max_tokens = resolved.max_tokens
        self.max_words = resolve_max_words(resolved.max_words)
        self.timeout: float | int | None = resolved.timeout
        self.num_retries: int | None = resolved.num_retries
        self.use_structured_output = use_structured_output
        self.use_ufun_tools = use_ufun_tools
        self.summarize_every = summarize_every
        self.summarize_keep = summarize_keep
        self.summarize_over_chars = summarize_over_chars
        self.include_reasoning = include_reasoning
        #: The hidden reasoning returned with the last LLM call's answer (the
        #: response's ``reasoning_content``), or None if it had none or the
        #: call failed. Never part of the conversation history.
        self.last_reasoning: str | None = None
        self.raise_on_parsing_error = raise_on_parsing_error
        self.verbose = verbose
        self.llm_kwargs = llm_kwargs or {}

        # Configurable prompts (use defaults if not provided)
        self._system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self._preferences_prompt = preferences_prompt or DEFAULT_PREFERENCES_PROMPT
        self._preferences_changed_prompt = (
            preferences_changed_prompt or DEFAULT_PREFERENCES_CHANGED_PROMPT
        )
        self._negotiation_start_prompt = (
            negotiation_start_prompt or DEFAULT_NEGOTIATION_START_PROMPT
        )
        self._round_prompt = round_prompt or DEFAULT_ROUND_PROMPT

        # Conversation history for the LLM (persistent across rounds)
        self._conversation_history: list[dict[str, str]] = []
        # Track if preferences have been sent
        self._preferences_sent: bool = False
        self.token_usage = TokenUsage()

    def get_model_string(self) -> str:
        """Get the model string for litellm.

        Returns:
            The full model string in litellm format (provider/model).
        """
        return litellm_model_string(self.provider, self.model)

    # =========================================================================
    # Configurable Prompt Properties
    # =========================================================================

    @property
    def system_prompt(self) -> str:
        """The system prompt for the LLM conversation.

        When set, the new system prompt will be used for all subsequent LLM calls.
        If changed mid-conversation, the conversation history is preserved but
        the new system prompt takes effect immediately.
        """
        return self._system_prompt

    @system_prompt.setter
    def system_prompt(self, value: str) -> None:
        """Set the system prompt.

        Args:
            value: The new system prompt.
        """
        self._system_prompt = value

    @property
    def preferences_prompt(self) -> str:
        """The prompt template sent when preferences are first set.

        Supports tags like {{outcome-space}}, {{utility-function}}, etc.
        Also supports {nmi_docstring} and {ufun_docstring} placeholders.
        """
        return self._preferences_prompt

    @preferences_prompt.setter
    def preferences_prompt(self, value: str) -> None:
        self._preferences_prompt = value

    @property
    def preferences_changed_prompt(self) -> str:
        """The prompt template sent when preferences change.

        Supports tags. Use {change_types} placeholder for change information.
        """
        return self._preferences_changed_prompt

    @preferences_changed_prompt.setter
    def preferences_changed_prompt(self, value: str) -> None:
        self._preferences_changed_prompt = value

    @property
    def negotiation_start_prompt(self) -> str:
        """The prompt template sent when negotiation starts.

        Supports tags like {{outcome-space}}, {{current-state}}, etc.
        """
        return self._negotiation_start_prompt

    @negotiation_start_prompt.setter
    def negotiation_start_prompt(self, value: str) -> None:
        self._negotiation_start_prompt = value

    @property
    def round_prompt(self) -> str:
        """The prompt template sent each round.

        Supports tags and {step}, {relative_time}, {running}, {offer_info}
        placeholders which are filled with the current state information.
        """
        return self._round_prompt

    @round_prompt.setter
    def round_prompt(self, value: str) -> None:
        self._round_prompt = value

    def process_prompt(self, prompt: str, state: SAOState | None = None) -> str:
        """Process a prompt, replacing all tags with their values.

        This method processes tags in the format {{tag_name:format(params)}}.
        Tags are automatically replaced with dynamic content based on the
        current negotiation context.

        Supported tags include:
        - {{outcome-space}} or {{outcome-space:json}}: The negotiation outcome space
        - {{utility-function}}: Your utility function
        - {{opponent-utility-function}}: Opponent's utility function (if known)
        - {{nmi}}: Negotiation mechanism interface information
        - {{current-state}}: Current negotiation state
        - {{reserved-value}}: Your reserved value, rendered as a sentence
          explaining that it is the utility you get with no agreement
          (use {{reserved-value:json}} for the bare number)
        - {{opponent-reserved-value}}: Opponent's reserved value (if known)
        - {{my-last-offer}}, {{my-first-offer}}: Your offers
        - {{opponent-last-offer}}, {{opponent-first-offer}}: Opponent's offers
        - {{history:text(k=5)}}: Last k items from negotiation history
        - {{trace}}, {{extended-trace}}, {{full-trace}}: Negotiation traces
        - {{utility:text(outcome={{opponent-last-offer}})}}: Compute utility

        Args:
            prompt: The prompt string containing tags.
            state: The current SAO state (optional).

        Returns:
            The prompt with all tags replaced.
        """
        return _process_prompt(prompt, self, state)  # type: ignore

    # =========================================================================
    # LLM Communication
    # =========================================================================

    def _call_llm(
        self,
        messages: list[dict[str, str]],
        require_json: bool = False,
        max_tokens: int | None = None,
        model_type: str | None = None,
        force_no_tools: bool = False,
    ) -> str:
        """Call the LLM and get a response.

        Args:
            messages: The conversation messages.
            require_json: If True and provider supports it, enforce JSON output.
            max_tokens: Per-call override for the output token cap. If None,
                uses the resolved max tokens. A provider-specific alias (e.g.,
                ``num_predict``) in ``self.llm_kwargs`` always takes precedence.
            model_type: Optional model type/tier (e.g. ``"fast"``, ``"accurate"``)
                to use for *this* call. When given, provider/model/effort/etc. are
                re-resolved from the ``NEGMAS_LLM_<...>_<VAR>_<TYPE>`` variables so
                different parts of the negotiator can use different models. When
                None, the negotiator's own construction-time settings are used.
            force_no_tools: Never offer ufun tools for this call, regardless of
                :attr:`use_ufun_tools` -- used internally for the conversation
                summarizer's own one-off call, which compresses text and has no
                need to compute utilities.

        Returns:
            The LLM response text.
        """
        cfg = effective_llm_config(self, model_type)
        # Utility-function tool-use is offered only when enabled and a ufun is
        # actually available to compute against.
        tools_enabled = (
            not force_no_tools and self.use_ufun_tools and self.ufun is not None
        )
        call_messages = list(messages)
        kwargs: dict[str, Any] = {
            "model": litellm_model_string(cfg.provider, cfg.model),
            **self.llm_kwargs,
        }
        # Model-dependent parameters: an explicit constructor/per-call value
        # wins; None resolves a model-appropriate default (larger token budget
        # for reasoning models, temperature omitted where unsupported). A
        # provider-specific alias in llm_kwargs takes precedence over both.
        apply_temperature(kwargs, cfg.provider, cfg.model, cfg.temperature)
        apply_max_tokens(
            kwargs,
            cfg.provider,
            cfg.model,
            max_tokens if max_tokens is not None else cfg.max_tokens,
        )
        apply_effort(kwargs, cfg.effort)
        apply_seed(kwargs, cfg.provider, cfg.model)

        if cfg.api_key:
            kwargs["api_key"] = cfg.api_key
        if cfg.api_base:
            kwargs["api_base"] = cfg.api_base
        if cfg.timeout is not None:
            kwargs["timeout"] = cfg.timeout
        if cfg.num_retries is not None:
            kwargs["num_retries"] = cfg.num_retries

        if tools_enabled:
            # A strict JSON-schema response_format and function tools cannot be
            # combined in the same request: a provider honoring the strict
            # schema emits schema-conforming content immediately and never
            # emits tool_calls. Tool-use wins here; ``_parse_llm_response``'s
            # regex-based JSON extraction (already used for providers without
            # structured-output support) covers the final answer instead.
            pass
        elif require_json and self.use_structured_output:
            # Add structured output / JSON mode if requested and supported
            if _supports_structured_output(cfg.provider):
                # Use full JSON schema for providers that support it
                kwargs["response_format"] = _NEGOTIATION_RESPONSE_SCHEMA
            elif _supports_json_mode(cfg.provider):
                # Fall back to basic JSON mode
                kwargs["response_format"] = {"type": "json_object"}

        # Add required headers for GitHub Copilot (simulates IDE client)
        if cfg.provider == "github_copilot":
            extra_headers = kwargs.get("extra_headers", {})
            extra_headers.update(_GITHUB_COPILOT_HEADERS)
            kwargs["extra_headers"] = extra_headers

        # Print prompt if verbose mode is enabled (using rich)
        console = Console() if self.verbose else None
        if self.verbose and console:
            console.print()
            # Create a table for the prompt header
            header = Table.grid(padding=(0, 1))
            header.add_column(style="bold cyan")
            header.add_row(f"LLM PROMPT ({cfg.provider}/{cfg.model})")
            console.print(Panel(header, style="cyan"))

            for msg in messages:
                role_style = "bold green" if msg["role"] == "assistant" else "bold blue"
                console.print(f"[{role_style}][{msg['role'].upper()}][/{role_style}]")
                console.print(msg["content"])
                console.print()

        # Time the LLM call(s). When tool-use is enabled this loops: run any
        # requested ufun tools in-process and feed results back until the
        # model gives a final (non-tool-call) answer.
        def _log_tool_call(name: str, arguments: str, result: Any) -> None:
            if self.verbose and console:
                console.print(
                    f"[dim green]ufun tool {name}({arguments}) -> {result}[/dim green]"
                )

        start_time = time.perf_counter()
        self.last_reasoning = None
        reasoning: list[str] = []
        response_text = run_llm_call(
            kwargs,
            call_messages,
            self.ufun,
            tools_enabled,
            self.token_usage,
            on_tool_call=_log_tool_call,
            reasoning_out=reasoning,
        )
        self.last_reasoning = "\n\n".join(reasoning) or None
        elapsed_time = time.perf_counter() - start_time

        # Print response if verbose mode is enabled (using rich)
        if self.verbose and console:
            console.print()
            # Create a panel for the response with timing info
            header = Table.grid(padding=(0, 1))
            header.add_column(style="bold green")
            header.add_column(justify="right", style="bold yellow")
            header.add_row(
                f"LLM RESPONSE ({cfg.provider}/{cfg.model})",
                f"[{elapsed_time:.2f}s]",
            )
            console.print(Panel(header, style="green"))

            # Try to format as JSON if it looks like JSON
            stripped = response_text.strip()
            if stripped.startswith("{") or stripped.startswith("["):
                try:
                    # Parse and re-format for pretty printing
                    parsed = json.loads(stripped)
                    formatted = json.dumps(parsed, indent=2)
                    syntax = Syntax(
                        formatted, "json", theme="monokai", line_numbers=False
                    )
                    console.print(syntax)
                except json.JSONDecodeError:
                    console.print(response_text)
            else:
                console.print(response_text)
            console.print()

        return response_text

    def _send_to_llm(
        self,
        message: str,
        role: str = "user",
        require_json: bool = False,
        model_type: str | None = None,
    ) -> str:
        """Send a message to the LLM and get a response.

        This adds the message to conversation history and returns the response.

        Args:
            message: The message content.
            role: The role (user or system).
            require_json: If True, enforce JSON output mode if supported.
            model_type: Optional model type/tier for this call (see
                :meth:`_call_llm`).

        Returns:
            The LLM response text.
        """
        # Build messages: system prompt + conversation history + new message.
        # The word budget is appended here rather than stored, so a custom
        # ``system_prompt`` stays verbatim on the attribute.
        messages = [{"role": "system", "content": self._system_prompt_for_call()}]

        messages.extend(self._conversation_history)
        messages.append({"role": role, "content": message})

        response = self._call_llm(
            messages, require_json=require_json, model_type=model_type
        )

        # Update conversation history
        self._conversation_history.append({"role": role, "content": message})
        self._conversation_history.append({"role": "assistant", "content": response})
        if self.summarize_every or self.summarize_over_chars:

            def _raw_call(system: str, user: str) -> str:
                return self._call_llm(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    force_no_tools=True,
                )

            self._conversation_history = maybe_summarize(
                self._conversation_history,
                every=self.summarize_every,
                over_chars=self.summarize_over_chars,
                keep=self.summarize_keep,
                raw_call=_raw_call,
            )

        return response

    def _system_prompt_for_call(self) -> str:
        """The system prompt actually sent, with the word budget appended.

        Bounding the answer by instruction keeps the token budget free for
        hidden reasoning; see :func:`negmas_llm.common.word_limit_instruction`.
        """
        limit = word_limit_instruction(self.max_words)
        return f"{self._system_prompt}\n{limit}\n" if limit else self._system_prompt

    def _build_base_system_prompt(self) -> str:
        """Build the base system prompt that sets up the LLM as a negotiator.

        Note: This method is kept for backward compatibility. The actual system
        prompt used is the `system_prompt` property.
        """
        return DEFAULT_SYSTEM_PROMPT

    # =========================================================================
    # Negotiation Lifecycle Callbacks
    # =========================================================================

    def on_preferences_changed(self, changes: list[PreferencesChange]) -> None:
        """Called when preferences (utility function) change.

        This sends the negotiation context to the LLM including:
        - NMI (mechanism information)
        - Outcome space
        - Your utility function
        - Opponent's utility function (if known)
        - Whether this is initial setup or a change

        Args:
            changes: List of preference changes that occurred.
        """
        super().on_preferences_changed(changes)

        # Determine if this is first time or a change
        is_first = not self._preferences_sent
        self._preferences_sent = True

        # Use the appropriate prompt template
        if is_first:
            prompt_template = self._preferences_prompt
        else:
            # Format change_types into the preferences_changed_prompt
            change_types = ", ".join(c.type.name for c in changes)
            prompt_template = self._preferences_changed_prompt.format(
                change_types=change_types
            )

        # Process tags in the prompt
        message = self.process_prompt(prompt_template, state=None)

        # Send to LLM (don't need to use the response, just inform it)
        response = self._send_to_llm(message)
        _ = response  # LLM acknowledgment

    def on_negotiation_start(self, state: GBState) -> None:
        """Called when negotiation starts.

        Informs the LLM that negotiation is beginning.

        Args:
            state: The initial negotiation state.
        """
        super().on_negotiation_start(state)

        # Process tags in the negotiation start prompt
        message = self.process_prompt(self._negotiation_start_prompt, state=None)
        response = self._send_to_llm(message)
        _ = response

    # =========================================================================
    # Main Decision Method (__call__)
    # =========================================================================

    def __call__(self, state: SAOState, dest: str | None = None) -> SAOResponse:
        """Make a negotiation decision.

        This is the main method called each round. It:
        1. Formats the current state for the LLM
        2. Asks the LLM for a decision
        3. Parses the response into an SAOResponse

        Args:
            state: The current negotiation state.
            dest: Target negotiator ID (None broadcasts to all).

        Returns:
            SAOResponse with response type, outcome, and optional data.
        """
        # Build the offer_info part
        offer_info_parts = []
        if state.current_offer is not None:
            offer_str = self._format_outcome(state.current_offer)
            offer_info_parts.append(f"The offer on the table is {offer_str}")
            if state.current_proposer:
                is_mine = state.current_proposer == self.id
                proposer_label = "you" if is_mine else state.current_proposer
                offer_info_parts.append(f" (proposed by {proposer_label})")
            offer_info_parts.append(".\n")

            # Utility of current offer (with defensive handling for invalid offers)
            if self.ufun is not None:
                try:
                    utility = self.ufun(state.current_offer)
                    reserved = self.reserved_value
                    offer_info_parts.append(
                        f"Your utility for this offer is {utility:.4f}"
                    )
                    if reserved is not None:
                        # Compact per-round reminder: the full explanation is in
                        # the preferences prompt, but the gloss is repeated here
                        # because this line is what the LLM actually compares
                        # against when deciding to accept.
                        offer_info_parts.append(
                            f" (your reserved value -- what you get if there is"
                            f" no agreement -- is {reserved:.4f})"
                        )
                    offer_info_parts.append(".\n")
                except (TypeError, ValueError):
                    # Invalid offer values, skip utility display
                    offer_info_parts.append(
                        "Your utility for this offer cannot be computed "
                        "(invalid offer).\n"
                    )
        else:
            offer_info_parts.append(
                "There is no offer on the table; you may make a proposal.\n"
            )

        offer_info = "".join(offer_info_parts)

        # Format the round prompt with placeholders
        message = self._round_prompt.format(
            step=state.step + 1,
            relative_time=state.relative_time,
            running=state.running,
            offer_info=offer_info,
        )

        # Process any tags in the prompt
        message = self.process_prompt(message, state=state)
        response_text = self._send_to_llm(message, require_json=True)

        # Parse the response
        response_type, outcome, text, reasoning = self._parse_llm_response(
            response_text, state
        )

        # Build response data (only include text; reasoning only if configured)
        response_data: dict[str, Any] | None = None
        if text or (reasoning and self.include_reasoning):
            response_data = {}
            if text:
                response_data["text"] = text
            if reasoning and self.include_reasoning:
                response_data["reasoning"] = reasoning

        return SAOResponse(
            response=response_type,
            outcome=outcome,
            data=response_data,
        )

    def _parse_llm_response(
        self, response_text: str, state: SAOState
    ) -> tuple[ResponseType, Outcome | None, str | None, str | None]:
        """Parse the LLM response into negotiation actions.

        Args:
            response_text: The raw LLM response.
            state: The current negotiation state.

        Returns:
            A tuple of (response_type, outcome, text, reasoning).
        """
        # Try to extract JSON from the response
        json_match = re.search(r"\{[\s\S]*\}", response_text)
        if not json_match:
            # Default to reject with no counter if parsing fails
            return ResponseType.REJECT_OFFER, None, None, None

        try:
            data = json.loads(json_match.group())
        except json.JSONDecodeError:
            return ResponseType.REJECT_OFFER, None, None, None

        # Parse response type
        response_type_str = data.get("response_type", "reject").lower()
        response_type_map = {
            "accept": ResponseType.ACCEPT_OFFER,
            "reject": ResponseType.REJECT_OFFER,
            "end": ResponseType.END_NEGOTIATION,
        }
        response_type = response_type_map.get(
            response_type_str, ResponseType.REJECT_OFFER
        )

        # Parse outcome
        outcome: Outcome | None = None
        outcome_data = data.get("outcome")
        if outcome_data is not None:
            if isinstance(outcome_data, list):
                outcome = tuple(outcome_data)
            elif isinstance(outcome_data, dict):
                # LLM returned a dict like {"issue1": "value1", "issue2": "value2"}
                # Convert to tuple in the correct issue order
                if self.nmi is not None and self.nmi.outcome_space is not None:
                    try:
                        issues = self.nmi.outcome_space.issues  # type: ignore[attr-defined]
                        if issues:
                            # Try to match by issue name
                            values = []
                            for issue in issues:
                                issue_name = issue.name
                                if issue_name in outcome_data:
                                    values.append(outcome_data[issue_name])
                                else:
                                    # Try case-insensitive match
                                    found = False
                                    for key, val in outcome_data.items():
                                        if key.lower() == issue_name.lower():
                                            values.append(val)
                                            found = True
                                            break
                                    if not found:
                                        # If we can't find a match, use values in order
                                        break
                            if len(values) == len(issues):
                                outcome = tuple(values)
                            else:
                                # Fallback: use dict values in order
                                outcome = tuple(outcome_data.values())
                    except AttributeError:
                        # Fallback: use dict values in order
                        outcome = tuple(outcome_data.values())
                else:
                    # No outcome space info, use dict values in order
                    outcome = tuple(outcome_data.values())

        # Parse text (message to send to opponent) and reasoning
        text = data.get("text")
        reasoning = data.get("reasoning")

        # Validate the outcome before returning
        if outcome is not None:
            outcome = self._validate_outcome(outcome)

        return response_type, outcome, text, reasoning

    def _validate_outcome(self, outcome: Outcome) -> Outcome | None:
        """Validate and fix an outcome to ensure it's compatible with the outcome space.

        Args:
            outcome: The outcome to validate.

        Returns:
            A valid outcome tuple, or None if the outcome cannot be fixed.

        Raises:
            ValueError: If raise_on_parsing_error is True and the outcome is invalid.
        """
        if outcome is None:
            return None

        # Check for None values in the outcome
        if any(v is None for v in outcome):
            msg = (
                f"LLM returned outcome with None values: {outcome}. "
                "Setting outcome to None (information-only message)."
            )
            if self.raise_on_parsing_error:
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=2)
            return None

        # If we have outcome space info, validate against it
        if self.nmi is not None and self.nmi.outcome_space is not None:
            try:
                # Check if outcome is valid in the outcome space
                if self.nmi.outcome_space.is_valid(outcome):  # type: ignore[attr-defined]
                    return outcome
                # If not valid, return None to reject this outcome
                msg = (
                    f"LLM returned invalid outcome: {outcome}. "
                    "Not valid in outcome space. "
                    "Setting to None (information-only message)."
                )
                if self.raise_on_parsing_error:
                    raise ValueError(msg)
                warnings.warn(msg, stacklevel=2)
                return None
            except (AttributeError, TypeError):
                pass

        return outcome

    def _format_outcome(self, outcome: Outcome) -> str:
        """Format an outcome for display.

        Args:
            outcome: The outcome to format.

        Returns:
            A formatted string representation.
        """
        if self.nmi is not None and self.nmi.outcome_space is not None:
            outcome_space = self.nmi.outcome_space
            try:
                issues = outcome_space.issues  # type: ignore[attr-defined]
                if issues:
                    parts = []
                    for i, value in enumerate(outcome):
                        if i < len(issues):
                            parts.append(f"{issues[i].name}={value}")
                        else:
                            parts.append(str(value))
                    return "{" + ", ".join(parts) + "}"
            except AttributeError:
                pass
        return str(outcome)

    # =========================================================================
    # Legacy format methods (kept for compatibility with components/meta)
    # =========================================================================

    def format_outcome_space(self, state: SAOState) -> str:
        """Format the outcome space for the LLM."""
        if self.nmi is None or self.nmi.outcome_space is None:
            return ""

        outcome_space = self.nmi.outcome_space
        try:
            os_dict = serialize(outcome_space)
            os_dict.pop("__python_class__", None)

            parts = [
                "The Outcome Space follows.",
                "",
                f"```json\n{json.dumps(os_dict, indent=2, default=str)}\n```",
                "",
                "Each outcome is a tuple of values, one per issue.",
            ]
            return "\n".join(parts)
        except Exception:
            return f"The Outcome Space follows.\n\n{outcome_space}\n"

    def format_own_ufun(self, state: SAOState) -> str:
        """Format your own utility function for the LLM."""
        if self.ufun is None:
            return _dedent("""
                Your Utility Function is not provided. You do NOT have a utility
                function. Negotiate using general principles and any
                instructions provided.
                """)

        try:
            ufun_dict = serialize(self.ufun)
            ufun_dict.pop("__python_class__", None)
            reserved = self.reserved_value
            ufun_str = str(self.ufun)

            parts = [
                "Your Utility Function follows.",
                "",
                "Higher utility is better for you.",
                "",
                f"Your utility function is {ufun_str}.",
                describe_reserved_value(
                    float(reserved) if reserved is not None else None, own=True
                ),
                "",
                "Full specification follows.",
                f"```json\n{json.dumps(ufun_dict, indent=2, default=str)}\n```",
            ]
            return "\n".join(parts)
        except Exception:
            reserved = self.reserved_value
            return _dedent(f"""
                Your Utility Function follows.

                Your utility function is {self.ufun}.
                """) + describe_reserved_value(
                float(reserved) if reserved is not None else None, own=True
            )

    def format_partner_ufun(self, state: SAOState) -> str:
        """Format the partner's utility function for the LLM."""
        partner_ufun = (
            self.private_info.get("opponent_ufun") if self.private_info else None
        )

        if partner_ufun is None:
            return _dedent("""
                The partner's Utility Function is unknown. Infer their
                preferences from their offers.
                """)

        try:
            ufun_dict = serialize(partner_ufun)
            ufun_dict.pop("__python_class__", None)
            reserved = getattr(partner_ufun, "reserved_value", None)
            ufun_str = str(partner_ufun)

            parts = [
                "The partner's Utility Function (known) follows.",
                "",
                f"Partner's utility function is {ufun_str}.",
            ]
            if reserved is not None:
                parts.append(describe_reserved_value(float(reserved), own=False))
            parts += [
                "",
                "Full specification follows.",
                f"```json\n{json.dumps(ufun_dict, indent=2, default=str)}\n```",
            ]
            return "\n".join(parts)
        except Exception:
            return _dedent(f"""
                The partner's Utility Function (known).

                Partner utility function is {partner_ufun}.
                """)

    def format_nmi_info(self) -> str:
        """Format the Negotiator Mechanism Interface (NMI) information."""
        if self.nmi is None:
            return ""

        parts = ["Mechanism information follows.", ""]

        n_steps = self.nmi.n_steps
        parts.append(
            f"    Max steps is {n_steps if n_steps is not None else 'unlimited'}."
        )

        time_limit = self.nmi.time_limit
        parts.append(
            "    Time limit is "
            + (f"{time_limit:.2f}s." if time_limit is not None else "unlimited.")
        )

        n_outcomes = self.nmi.n_outcomes
        if n_outcomes is not None:
            parts.append(f"    Total outcomes is {n_outcomes}.")

        n_negotiators = self.nmi.n_negotiators
        if n_negotiators is not None:
            parts.append(f"    Number of negotiators is {n_negotiators}.")

        if hasattr(self.nmi, "dynamic_entry") and self.nmi.dynamic_entry is not None:
            parts.append(f"    Dynamic entry is {self.nmi.dynamic_entry}.")

        if hasattr(self.nmi, "annotation") and self.nmi.annotation:
            parts.append(f"    Annotation is {self.nmi.annotation}.")

        parts.append("")
        return "\n".join(parts)

    def format_state(self, state: SAOState, offer: Outcome | None = None) -> str:
        """Format the complete SAOState for the LLM."""
        parts = ["Current state follows.", ""]

        parts.append(f"    Step is {state.step}.")
        parts.append(f"    Relative time is {state.relative_time:.2%}.")

        display_offer = offer if offer is not None else state.current_offer
        if display_offer is not None:
            offer_str = self._format_outcome(display_offer)
            parts.append(f"    Current offer is {offer_str}.")
            if state.current_proposer:
                parts.append(f"    Proposer is {state.current_proposer}.")

            if self.ufun is not None:
                utility = self.ufun(display_offer)
                parts.append(
                    f"    Your utility for the current offer is {utility:.4f}."
                )

            partner_ufun = (
                self.private_info.get("opponent_ufun") if self.private_info else None
            )
            if partner_ufun is not None:
                try:
                    partner_utility = partner_ufun(display_offer)
                    parts.append(
                        "    Partner utility for the current offer is "
                        f"{partner_utility:.4f}."
                    )
                except Exception:
                    pass
        else:
            parts.append("    No current offer is on the table.")

        parts.append(f"    Number of acceptances is {state.n_acceptances}.")
        parts.append(f"    Running is {state.running}.")

        if state.broken:
            parts.append("    Status is BROKEN.")
        if state.timedout:
            parts.append("    Status is TIMED OUT.")
        if state.agreement is not None:
            agreement_str = self._format_outcome(state.agreement)
            parts.append(f"    Agreement is {agreement_str}.")

        if hasattr(state, "new_offers") and state.new_offers:
            parts.append("")
            parts.append("Recent offers this step:")
            for proposer, prop_offer in state.new_offers:
                if prop_offer is not None:
                    offer_str = self._format_outcome(prop_offer)
                    parts.append(f"        {proposer} offered {offer_str}.")
                else:
                    parts.append(f"        {proposer} offered nothing.")

        parts.append("")
        return "\n".join(parts)


# =============================================================================
# Specialized subclasses for common providers
# =============================================================================


class OpenAINegotiator(LLMNegotiator):
    """LLM Negotiator using OpenAI models.

    Args:
        model: OpenAI model name (default: "gpt-4o").
        api_key: OpenAI API key (uses OPENAI_API_KEY env var if not provided).
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "openai"
    DEFAULT_MODEL = "gpt-4o"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            **kwargs,
        )


class AnthropicNegotiator(LLMNegotiator):
    """LLM Negotiator using Anthropic Claude models.

    Args:
        model: Anthropic model name (default: "claude-sonnet-4-20250514").
        api_key: Anthropic API key (uses ANTHROPIC_API_KEY env var if not provided).
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "anthropic"
    DEFAULT_MODEL = "claude-sonnet-4-20250514"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            **kwargs,
        )


class GeminiNegotiator(LLMNegotiator):
    """LLM Negotiator using Google Gemini models.

    Args:
        model: Gemini model name (default: "gemini-2.0-flash").
        api_key: Google API key (uses GOOGLE_API_KEY env var if not provided).
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "gemini"
    DEFAULT_MODEL = "gemini-2.0-flash"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            **kwargs,
        )


class CohereNegotiator(LLMNegotiator):
    """LLM Negotiator using Cohere models.

    Args:
        model: Cohere model name (default: "command-r-plus").
        api_key: Cohere API key (uses COHERE_API_KEY env var if not provided).
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "cohere"
    DEFAULT_MODEL = "command-r-plus"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            **kwargs,
        )


class MistralNegotiator(LLMNegotiator):
    """LLM Negotiator using Mistral AI models.

    Args:
        model: Mistral model name (default: "mistral-large-latest").
        api_key: Mistral API key (uses MISTRAL_API_KEY env var if not provided).
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "mistral"
    DEFAULT_MODEL = "mistral-large-latest"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            **kwargs,
        )


class GroqNegotiator(LLMNegotiator):
    """LLM Negotiator using Groq-hosted models.

    Args:
        model: Groq model name (default: "llama-3.3-70b-versatile").
        api_key: Groq API key (uses GROQ_API_KEY env var if not provided).
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "groq"
    DEFAULT_MODEL = "llama-3.3-70b-versatile"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            **kwargs,
        )


class TogetherAINegotiator(LLMNegotiator):
    """LLM Negotiator using Together AI hosted models.

    Args:
        model: Together AI model name
            (default: "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo").
        api_key: Together AI API key (uses TOGETHER_API_KEY env var if not provided).
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "together_ai"
    DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            **kwargs,
        )


class AzureOpenAINegotiator(LLMNegotiator):
    """LLM Negotiator using Azure OpenAI Service.

    Args:
        model: Azure deployment name.
        api_key: Azure OpenAI API key.
        api_base: Azure OpenAI endpoint URL.
        api_version: Azure OpenAI API version (default: "2024-02-15-preview").
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "azure"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        api_version: str = "2024-02-15-preview",
        **kwargs: Any,
    ) -> None:
        llm_kwargs = kwargs.pop("llm_kwargs", {}) or {}
        llm_kwargs["api_version"] = api_version
        super().__init__(
            model=model,
            api_key=api_key,
            api_base=api_base,
            llm_kwargs=llm_kwargs,
            **kwargs,
        )


class AWSBedrockNegotiator(LLMNegotiator):
    """LLM Negotiator using AWS Bedrock.

    Args:
        model: Bedrock model ID (default: "anthropic.claude-3-sonnet-20240229-v1:0").
        aws_region: AWS region (default: "us-east-1").
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "bedrock"
    DEFAULT_MODEL = "anthropic.claude-3-sonnet-20240229-v1:0"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        aws_region: str = "us-east-1",
        **kwargs: Any,
    ) -> None:
        llm_kwargs = kwargs.pop("llm_kwargs", {}) or {}
        llm_kwargs["aws_region_name"] = aws_region
        super().__init__(
            model=model,
            llm_kwargs=llm_kwargs,
            **kwargs,
        )


class GitHubCopilotNegotiator(LLMNegotiator):
    """LLM Negotiator using GitHub Copilot.

    GitHub Copilot uses OAuth device flow for authentication. On first use,
    you'll be prompted to visit a URL and enter a code to authenticate.
    After authentication, tokens are cached locally.

    Pre-authentication: Set GITHUB_COPILOT_TOKEN_DIR environment variable
    to point to a directory containing cached tokens (access-token file).

    Args:
        model: Model name (default: "gpt-4o").
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "github_copilot"
    DEFAULT_MODEL = "gpt-4o"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        **kwargs: Any,
    ) -> None:
        # Ensure extra_headers are included via llm_kwargs
        llm_kwargs = kwargs.pop("llm_kwargs", {}) or {}
        extra_headers = llm_kwargs.get("extra_headers", {})
        extra_headers.update(_GITHUB_COPILOT_HEADERS)
        llm_kwargs["extra_headers"] = extra_headers
        super().__init__(
            model=model,
            llm_kwargs=llm_kwargs,
            **kwargs,
        )


# =============================================================================
# Specialized subclasses for open-source/local models
# =============================================================================


_OLLAMA_CLOUD_API_BASE = "https://ollama.com"


class OllamaNegotiator(LLMNegotiator):
    """LLM Negotiator using Ollama for local or cloud model inference.

    Supports both a local ``ollama serve`` instance and Ollama Cloud /
    Turbo (``https://ollama.com``). When ``api_key`` is supplied — or the
    ``OLLAMA_API_KEY`` env var is set — and ``api_base`` is not pinned,
    the Cloud endpoint is used; otherwise the local URL is resolved from
    ``OLLAMA_HOST``.

    Args:
        model: Ollama model name (default: DEFAULT_MODELS["ollama"]).
        api_base: Ollama server URL. When ``None`` (the default), the URL
            is resolved automatically: ``https://ollama.com`` if an API
            key is available, else the value of ``OLLAMA_HOST`` (the same
            variable ``ollama serve`` reads), else
            ``http://localhost:11434``. Pass an explicit string to pin a
            specific endpoint regardless of the environment.
        api_key: API key for Ollama Cloud / Turbo. Defaults to the
            ``OLLAMA_API_KEY`` env var. Leave ``None`` for unauthenticated
            local deployments.
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "ollama"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_base: str | None = None,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        if api_key is None:
            api_key = os.environ.get("OLLAMA_API_KEY") or None
        if api_base is None:
            api_base = _OLLAMA_CLOUD_API_BASE if api_key else resolve_ollama_api_base()
        super().__init__(
            model=model,
            api_base=api_base,
            api_key=api_key,
            **kwargs,
        )


class VLLMNegotiator(LLMNegotiator):
    """LLM Negotiator using vLLM server for local model inference.

    Args:
        model: Model name as configured in vLLM.
        api_base: vLLM server URL (default: "http://localhost:8000/v1").
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    # vLLM exposes an OpenAI-compatible API, so litellm routes it via "openai".
    DEFAULT_PROVIDER = "openai"
    DEFAULT_MODEL = "local-model"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_base: str = "http://localhost:8000/v1",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_base=api_base,
            **kwargs,
        )


class LMStudioNegotiator(LLMNegotiator):
    """LLM Negotiator using LM Studio for local model inference.

    Args:
        model: Model name (default: "local-model").
        api_base: LM Studio server URL (default: "http://localhost:1234/v1").
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    # LM Studio exposes an OpenAI-compatible API (litellm routes it via "openai").
    DEFAULT_PROVIDER = "openai"
    DEFAULT_MODEL = "local-model"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_base: str = "http://localhost:1234/v1",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_base=api_base,
            **kwargs,
        )


class TextGenWebUINegotiator(LLMNegotiator):
    """LLM Negotiator using text-generation-webui (oobabooga) server.

    Args:
        model: Model name.
        api_base: Server URL (default: "http://localhost:5000/v1").
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    # oobabooga exposes an OpenAI-compatible API (litellm routes it via "openai").
    DEFAULT_PROVIDER = "openai"
    DEFAULT_MODEL = "local-model"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_base: str = "http://localhost:5000/v1",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_base=api_base,
            **kwargs,
        )


class HuggingFaceNegotiator(LLMNegotiator):
    """LLM Negotiator using Hugging Face Inference API.

    Args:
        model: Hugging Face model ID (default: "meta-llama/Llama-3.2-3B-Instruct").
        api_key: Hugging Face API token (uses HF_TOKEN env var if not provided).
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "huggingface"
    DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            **kwargs,
        )


class OpenRouterNegotiator(LLMNegotiator):
    """LLM Negotiator using OpenRouter API.

    OpenRouter provides access to many models through a unified API.

    Args:
        model: OpenRouter model name (default: "openai/gpt-4o").
        api_key: OpenRouter API key (uses OPENROUTER_API_KEY env var if not provided).
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "openrouter"
    DEFAULT_MODEL = "openai/gpt-4o"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            **kwargs,
        )


class DeepSeekNegotiator(LLMNegotiator):
    """LLM Negotiator using DeepSeek models.

    Args:
        model: DeepSeek model name (default: "deepseek-chat").
        api_key: DeepSeek API key (uses DEEPSEEK_API_KEY env var if not provided).
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "deepseek"
    DEFAULT_MODEL = "deepseek-chat"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            **kwargs,
        )


class DashScopeNegotiator(LLMNegotiator):
    """LLM Negotiator using Alibaba DashScope (Qwen) models.

    Args:
        model: DashScope model name (default: "qwen3-4b-instruct").
        api_key: DashScope API key (uses DASHSCOPE_API_KEY env var if not provided).
        **kwargs: Additional arguments passed to LLMNegotiator.
    """

    DEFAULT_PROVIDER = "dashscope"
    DEFAULT_MODEL = "qwen3-4b-instruct"
    LOCK_PROVIDER = True

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            **kwargs,
        )