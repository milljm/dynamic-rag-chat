""" Model Orchestration """
import re
from langchain_openai import ChatOpenAI
try:
    from .chat_utils import ChatOptions, RAGTag, reasoning_effort  # Type hints
    from .sd_client import sd_enabled
    from .think_tags import install_reasoning_patches
except ImportError:  # loaded as a top-level module (test harness)
    from chat_utils import ChatOptions, RAGTag, reasoning_effort  # Type hints
    from sd_client import sd_enabled
    from think_tags import install_reasoning_patches

install_reasoning_patches()

MAX_AGENT_CALLS = 2
# Story replies are hard-capped at 300 words by <WRITING_STYLE> (~450
# tokens) plus a small reasoning allowance. A huge completion budget gives
# a skipped-EOS continuation room to "double post" a second take of the
# scene inside one stream (vector_data turn 11: 621 tokens of two takes).
# Story/nsfw roles are therefore clamped to `story_completion_cap`
# (.chat.yaml / --story-completion-cap, default = this constant; 0
# disables the clamp); every other role keeps the configured budget
# (agent/vision can genuinely need the room). When a stream ends because
# the budget ran out (finish_reason 'length') both UIs alert the user —
# see RenderWindow.last_finish_reason and spur-server _iter_sse_chunks.
STORY_COMPLETION_CAP = 2000
# Tagger often scores these 1.0 anyway; force a search when the query is live.
_LIVE_QUERY = re.compile(
    r'(?ix)'
    r'(stock\s+price|share\s+price|ticker\b|price\s+of\b'
    r'|weather\b|current\s+events?'
    r'|right\s+now|as\s+of\b|just\s+released'
    r'|latest\s+(version|release|news|price))'
)
# A bare URL in the query means the user supplied a page to read. The
# search agent has no fetch tool, so auto-firing it on URL turns just
# burns Tavily calls; the answering model's NEED_URL scrape handles these.
_URL_QUERY = re.compile(r'https?://\S+', re.IGNORECASE)
# Trivial queries that are pure greetings/farewells - never need web search.
# Note: This uses fullmatch so "hi what's the stock price" does NOT match.
_TRIVIAL_QUERY = re.compile(
    r'(?i)^(\s*(hi|hello|hey|howdy|greetings?|yo|yoo?\b|h(i|ey)\s*there|sup|wazzup)\s*[.!?]?)?$'
    r'|^(thanks?|thank\s*(you|u)|thx|ty|cheers|yw)\s*[.!?]?$'
    r'|^(bye|bbl?|brb|gtg|kthxbye|c\s*ya|see\s*ya)\s*[.!?]?$'
)

class Orchestration():
    """
    ### Orchestration

    One ``ChatOpenAI`` client per role (story, polisher, vision, agent,
    coder, casual, …). ``route()`` picks who answers this turn from
    tags plus ``documents`` flags (agent, SD, images).

    *Class init args:*
        .. code-block:: python
            console: Console
            args: ChatOptions  # hosts, model names, temps, thinking flags

    *Usage:*
        - construct once per session:
            .. code-block:: python
                orch = Orchestration(console, args)

        - pick the live LLM:
            .. code-block:: python
                llm = orch.route(meta_tags, documents)
                name = orch.get_route_name(meta_tags, documents)

        - fetch a specific role:
            .. code-block:: python
                story = orch.get_model('story')
    """
    # Role key → ChatOptions field carrying its reasoning-effort knob.
    _REASONING_FIELDS = {
        'story': 'model_reasoning_effort',
        'polisher': 'polisher_reasoning_effort',
        'vision': 'vision_reasoning_effort',
        'audio': 'audio_reasoning_effort',
        'agent': 'agent_reasoning_effort',
        'nsfw': 'nsfw_reasoning_effort',
        'casual': 'casual_reasoning_effort',
        'coding': 'coder_reasoning_effort',
        'structured': 'structured_reasoning_effort',
        'general': 'general_reasoning_effort',
    }

    # Tagger vocabulary (tagging_human.md §6) is deliberately opaque so the
    # light LLM must classify from the route descriptions alone. The emitted
    # IDs map onto the internal role keys here; legacy semantic names still
    # route so old prompts/logs never break. type_3 is reserved for vision —
    # the tagger is told never to emit it.
    _MODE_ALIASES = {
        'type_1': 'general',
        'type_2': 'casual',
        'type_3': 'vision',
        'type_4': 'coding',
        'type_5': 'structured',
        # Legacy vocabulary from older prompts / stored tags. 'vision' was
        # never a legal tagger output but the guard historically caught it.
        'general': 'general',
        'casual': 'casual',
        'coding': 'coding',
        'structured': 'structured',
        'vision': 'vision',
    }

    def __init__(self, console, args: ChatOptions):
        """Build one ChatOpenAI client per orchestrated role."""
        self.console = console
        self.args = args
        disable_thinking = args.disable_thinking
        think = not disable_thinking
        # Keep model-side thinking on (chat template). Do NOT let the server
        # (LM Studio / llama.cpp) parse generic <think> as a stream delimiter —
        # MiniMax-M3 uses <mm:think> and often *mentions* <think> in prose,
        # which used to abort the OpenAI stream at that token.
        extra_body = {
            'thinking': {'type': 'disabled' if not think else 'enabled'},
            'reasoning_format': 'none',
            'chat_template_kwargs': {
                'enable_thinking': think,
                'include_reasoning': think,
                'think': think,
                'top_k': 50,
            },
        }
        self.__llm = {}
        for name, spec in self._model_specs(args).items():
            role_body = dict(extra_body)
            field = self._REASONING_FIELDS.get(name, '')
            effort = reasoning_effort(getattr(args, field, '')) if field else ''
            if effort:
                # Only sent when a valid level is set, so servers without
                # the knob never see it in their request body.
                role_body['reasoning_effort'] = effort
            self.__llm[name] = ChatOpenAI(
                **spec,
                **self._shared_llm_kwargs(args, role_body, name),
            )

    @staticmethod
    def _role_model(value) -> str:
        """ChatOpenAI requires a string; unset optional roles use 'None'."""
        text = '' if value is None else str(value).strip()
        return text or 'None'

    @staticmethod
    def _model_specs(args: ChatOptions) -> dict:
        """Per-role base_url / model / temperature / top_p."""
        model = Orchestration._role_model(args.model)
        return {
            'story': {
                'base_url': args.host, 'model': model,
                'temperature': args.model_temp, 'top_p': args.model_topp,
            },
            'polisher': {
                'base_url': args.polisher_host,
                'model': Orchestration._role_model(args.polisher_llm),
                'temperature': args.polisher_temp, 'top_p': args.polisher_topp,
            },
            'vision': {
                'base_url': args.vision_host,
                'model': Orchestration._role_model(args.vision_llm),
                'temperature': args.vision_temp, 'top_p': args.vision_topp,
            },
            'audio': {
                'base_url': args.audio_host,
                'model': Orchestration._role_model(args.audio_llm),
                'temperature': args.audio_temp, 'top_p': args.audio_topp,
            },
            'agent': {
                'base_url': args.agent_host,
                'model': Orchestration._role_model(args.agent_llm),
                'temperature': args.agent_temp, 'top_p': args.agent_topp,
            },
            'nsfw': {
                'base_url': args.nsfw_host,
                'model': Orchestration._role_model(args.nsfw_llm) if args.nsfw_llm else model,
                'temperature': args.nsfw_temp, 'top_p': args.nsfw_topp,
            },
            'casual': {
                'base_url': args.casual_host,
                'model': Orchestration._role_model(args.casual_llm) if args.casual_llm else model,
                'temperature': args.casual_temp, 'top_p': args.casual_topp,
            },
            'coding': {
                'base_url': args.coder_host,
                'model': Orchestration._role_model(args.coder_llm) if args.coder_llm else model,
                'temperature': args.coder_temp, 'top_p': args.coder_topp,
            },
            'structured': {
                'base_url': args.structured_host,
                'model': (Orchestration._role_model(args.structured_llm)
                          if args.structured_llm else model),
                'temperature': args.structured_temp, 'top_p': args.structured_topp,
            },
            'general': {
                'base_url': args.general_host,
                'model': Orchestration._role_model(args.general_llm) if args.general_llm else model,
                'temperature': args.general_temp, 'top_p': args.general_topp,
            },
        }

    @staticmethod
    def completion_budget(args: ChatOptions, role: str = '') -> int:
        """Effective ``max_completion_tokens`` budget for *role*.

        story/nsfw clamp the configured budget to ``story_completion_cap``
        (0 disables the clamp); every other role keeps the configured
        budget. Single source of truth for the LLM kwargs and for the
        "cap reached" notices both UIs show when a stream reports
        finish_reason 'length'.
        """
        completion = int(args.completion_tokens)
        cap = int(getattr(args, 'story_completion_cap', STORY_COMPLETION_CAP) or 0)
        if role in ('story', 'nsfw') and cap > 0:
            completion = min(completion, cap)
        return completion

    @staticmethod
    def _shared_llm_kwargs(args: ChatOptions, extra_body: dict,
                           role: str = '') -> dict:
        """Constructor kwargs shared by every ChatOpenAI role."""
        return {
            'frequency_penalty': args.frequency_penalty,
            'presence_penalty': args.presence_penalty,
            'streaming': True,
            'max_completion_tokens': Orchestration.completion_budget(args, role),
            'stop_sequences': ['<END_BEAT>', '<END_TURN>'],
            'api_key': args.api_key,
            'extra_body': extra_body,
            'seed': args.seed,
            'output_version': 'v0',
            'use_responses_api': False,
        }

    def _route_story(self, documents)->ChatOpenAI:
        """Pick NSFW vs story for non-assistant turns."""
        if documents.get('explicit', False):
            return self.get_model('nsfw')
        return self.get_model('story')

    @staticmethod
    def _requires_vision(documents)->bool:
        """True when the turn includes attached images or an analyzed video."""
        if documents.get('dynamic_images', []):
            return True
        if documents.get('has_video'):
            return True
        return False

    def requires_sd(self, documents: dict | None = None) -> bool:
        """True only when Image is on (use_sd) or story illustrate."""
        documents = documents or {}
        if not sd_enabled(getattr(self.args, 'sd_server', '')):
            return False
        if documents.get('sd_ran'):
            return False
        if documents.get('illustrate_scene'):
            return True
        if not self.args.assistant_mode:
            return False
        if documents.get('use_sd'):
            return True
        return False

    def sd_llm(self):
        """Tool-calling model that writes A1111 prompts. Vision is not used."""
        agent = self.__llm.get('agent')
        if agent is not None and agent.model_name != 'None':
            return agent
        return self.__llm['general']

    # pylint: disable=too-many-return-statements,too-many-branches
    # (trigger ladder: each rule either short-circuits or falls through)
    def requires_agent(self, meta_tags: list[RAGTag], documents)->bool:
        """True when this turn should run AgentExecutor (capped at 2)."""
        if not self.args.assistant_mode or self.__llm['agent'].model_name == 'None':
            return False

        # Trivial queries (pure greetings/farewells) never need web search.
        query = str(documents.get('user_query') or '').strip()
        if _TRIVIAL_QUERY.fullmatch(query):
            return False

        answer_confidence = float(1.0)  # Safe default: if missing, assume no search needed
        for tag in meta_tags:
            if tag.tag == 'answer_confidence':
                answer_confidence = float(tag.content)

        # Hard cap: get_messages may run the agent twice (initial + follow-up)
        if int(documents.get('agent_calls', 0)) >= MAX_AGENT_CALLS:
            return False
        # Agent previously invoked (get_messages recurses after the search)
        if documents.get('agent_ran', False):
            return False
        # Follow-up round from _invoke_web_agent: the first search answered
        # partially and the follow-up judge asked for one refined query.
        if documents.get('agent_followup'):
            return True
        # \agent command or the Spur Agent toggle set use_agent AND
        # in_line_commands; the pre-processor's search_internet tag sets
        # use_agent alone. Explicit requests always win.
        commands = documents.get('in_line_commands') or []
        explicit_agent = 'agent' in commands
        if documents.get('use_agent'):
            if explicit_agent or not _URL_QUERY.search(query):
                return True
        if self.requires_sd(documents):
            return False
        # A user-supplied URL is the answering model's NEED_URL job — the
        # search agent cannot read a page, so searching for the URL burns
        # iterations and fails. Suppress the automatic triggers (live-query
        # regex, low answer_confidence, tagger search_internet) and let the
        # answering model choose NEED_URL / NEED_SEARCH instead. An explicit
        # \agent request above still wins.
        if _URL_QUERY.search(query) and not explicit_agent:
            return False
        # Trivial queries already handled above; check for live query indicators.
        if _LIVE_QUERY.search(query) and not (
                documents.get('has_images') or documents.get('dynamic_images')
                or documents.get('has_files')
                or documents.get('attached_files_note')):
            return True
        # Agent requested (via confidence threshold or explicit command)
        if answer_confidence <= float(self.args.distrust_confidence):
            if self.args.debug:
                self.console.print(
                    f'DEBUG: WEB SEARCH TRIGGERED - confidence={answer_confidence} '
                    f'<= threshold={self.args.distrust_confidence}',
                    style=f'color({self.args.color})', highlight=False)
            return True
        if explicit_agent:
            return True

        return False

    @classmethod
    def _extract_mode(cls, meta_tags: list[RAGTag],
                      documents: dict | None = None)->str:
        """Read assistant_mode from pre-processor tags → internal role key.

        The tagger emits opaque IDs (type_1..type_5, see tagging_human.md §6)
        so it must classify from the descriptions alone; ``_MODE_ALIASES``
        translates them onto role keys. Unknown values fall back to the
        general role. Vision is never a tagger decision — only attached
        pixels force it.
        """
        raw_mode = 'type_1'
        for tag in meta_tags:
            if tag.tag == 'assistant_mode':
                raw_mode = str(tag.content).lower().strip()
        route = cls._MODE_ALIASES.get(raw_mode, 'general')
        if route == 'vision' and not Orchestration._requires_vision(
                documents or {},
        ):
            return 'structured'
        return route

    def _route_assistant(self, meta_tags, documents)->ChatOpenAI:
        """Pick agent / vision / tagged assistant model."""
        if self.requires_sd(documents):
            return self.sd_llm()
        if documents.get('sd_ran'):
            return self.get_model('casual')
        if self.requires_agent(meta_tags, documents):
            return self.get_model('agent')

        if self._requires_vision(documents):
            return self.get_model('vision')

        assistant_mode = self._extract_mode(meta_tags, documents)
        if self.args.debug:
            self.console.print(f'DEBUG: DYNAMIC MODEL CHOSEN: {assistant_mode}',
                                style=f'color({self.args.color})',highlight=False)
        return self.__llm.get(assistant_mode, self.__llm['general'])

    def name_of(self, llm) -> str:
        """Role key for a ChatOpenAI instance (story, nsfw, coding, …)."""
        for name, client in self.__llm.items():
            if client is llm:
                return name
        return ''

    def get_route_name(self, meta_tags: list[RAGTag],
                       documents: dict | None = None) -> str:
        """Return the orchestrator role chosen for this turn."""
        documents = documents or {}
        if not self.args.assistant_mode:
            if documents.get('explicit', False):
                return 'nsfw'
            return 'story'
        if self.requires_sd(documents):
            return 'sd'
        if documents.get('sd_ran'):
            return 'casual'
        if self.requires_agent(meta_tags, documents):
            return 'agent'
        if self._requires_vision(documents):
            return 'vision'
        return self._extract_mode(meta_tags, documents)

    def get_rout_name(self, meta_tags: list[RAGTag],
                      documents: dict | None = None) -> str:
        """Alias kept for the TUI footer."""
        return self.get_route_name(meta_tags, documents)

    def route(self, meta_tags: list[RAGTag], documents: dict | None = None)->ChatOpenAI:
        """
        Return suitable LLM based on chat mode and/or special context in documents
        """
        documents = documents or {}

        if not self.args.assistant_mode:
            return self._route_story(documents)

        return self._route_assistant(meta_tags, documents)

    def get_model(self, model)->ChatOpenAI:
        """ return a specific ChatOpenAI model object """
        return self.__llm[model]
