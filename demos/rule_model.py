"""
An introductory demo for the pyClarion library.

To be studied after `similarity_model.py`.

This demo showcases pyClarion's symbolic rule authoring and processing 
capabilities. The model runs dimension- and value-oriented match queries, where 
data in WM is matched to targets in a goal structure (GS). In this particular 
case, the relevant matches quantify over shape and color values.

PyClarion can represent symbolic rules with up to one variable. Under the 
hood, rules are compiled into localist networks linking feature, chunk, and 
rule nodes. Variable bindings are captured via instantiation, and rule 
selection is driven by partial matches, via bottom-up and top-down activations. 
See Mekik & Sun (2026) for further discussion.

See `rule_model.log` for a trace. 
"""


import enum
import logging
from typing import Final, Any, Self

from textwrap import indent, wrap

from pyClarion.components import (Input, Source, PolytomousParams, 
    ChunkStore, BottomUp, TopDown, Accumulator, AccumulatorUpdate, 
    AccumulatorReset, Polytomous, PolytomousSelection, ActionRuleNexus, 
    RuleParams, RuleSelection, Pool, PoolPropagation, Dispatch, Poll)
from pyClarion.events import (Process, Event, Start, Stop, State, 
    Status, Fluent, Transition)
from pyClarion.knowledge import (Root, ParamFamily, BusFamily, Atoms, Buses, 
    Chunks, Rules, Atom, Bus, get_chunks, DataFamily, this, var, rule, Params) 
from pyClarion.numdicts import NumDict, Dyad


class Shape(Atoms):
    circle: Atom
    square: Atom
    triangle: Atom


class Color(Atoms):
    red: Atom
    green: Atom
    blue: Atom


class Match(Atoms):
    by_dim: Atom
    by_val: Atom


class Evaluation(Atoms):
    false: Atom
    true: Atom


class Main(Buses):
    wm: Bus
    gs: Bus


class Layout(BusFamily):
    main: Main


class Implicit(DataFamily):
    shape: Shape
    color: Color
    match: Match
    eval: Evaluation
    rules: Rules


class Explicit(DataFamily):
    lhs: Chunks
    rhs: Chunks


class Parameters(ParamFamily):
    rules: RuleParams
    action: PolytomousParams
    pool: Params


class KeySpace(Root):
    b: Layout
    d: Implicit
    e: Explicit
    p: Parameters

    def __init__(self) -> None:
        super().__init__()

        #####################
        # Rule Declarations #
        #####################

        b, d, e = self.b, self.d, self.e
        e.lhs = Chunks(b.main * d)
        e.rhs = Chunks(b.main.wm * d.eval)
        d.rules = Rules(e.lhs, e.rhs)

        with d.rules:

            # Existential WM Query / Dimensional Test
            # (for each dimension, ensure at least one goal feature is in wm)
    
            dim_match_found = rule(
                "dim_match_found" ^
                + b.main.gs ** d.match.by_dim
                + b.main.gs ** var(d)
                + b.main.wm ** var(d)
                - b.main.wm ** this.rule_group
                >>
                + b.main.wm ** d.eval._
            )
            rule(
                "dim_match_false" ^
                + b.main.gs ** d.match.by_dim
                + b.main.gs ** var(d).dim
                - b.main.wm ** dim_match_found(var(d).dim)
                >>
                + b.main.wm ** d.eval.false
            )
            rule(
                "dim_match_true" ^
                + b.main.gs ** d.match.by_dim
                >>
                + b.main.wm ** d.eval.true
            )

            # Universal WM Query / Value Test 
            # (for each dimension, every goal feature is in wm)

            val_match_found = rule(
                "val_match_found" ^
                + b.main.gs ** d.match.by_val
                + b.main.gs ** var(d)
                + b.main.wm ** var(d)
                - b.main.wm ** this.rule_instance
                >>
                + b.main.wm ** d.eval._)
            rule(
                "val_match_false" ^
                + b.main.gs ** d.match.by_val
                + b.main.gs ** var(d)
                - b.main.wm ** val_match_found(var(d))
                >>
                + b.main.wm ** d.eval.false)
            rule(
                "val_match_true" ^
                +  b.main.gs ** d.match.by_val
                >>
                + b.main.wm ** d.eval.true)


class AgentStatus(Fluent):
    ACTIVE = enum.auto()
    CLEANUP = enum.auto()


class Agent(Process[KeySpace]):
    src: Final[Source]
    ctx: Final[Accumulator]
    lhs: Final[ChunkStore]
    rhs: Final[ChunkStore]
    pool: Final[Pool]
    rules: Final[ActionRuleNexus[Rules, RuleParams]]
    action: Final[Polytomous]
    dispatch: Final[Dispatch]

    @property
    def input(self) -> State:
        return self.lhs.input_bu

    @input.setter
    def input(self, state: State) -> None:
        self.lhs.input_bu = state

    def __init__(self, name: str, root: KeySpace | None = None) -> None:
        if root is None:
            root = KeySpace()
        super().__init__(name, root)
        ks = self.system.root
        rules = ks.d.rules
        lhs, rhs = get_chunks(rules)
        dyad_ipt = ks.b.main * ks.d
        dyad_ctx = ks.b.main.wm * rules
        dyad_out = ks.b.main.wm * ks.d.eval
        with self:
            self.src = Source(f"{name}.src", dyad_ipt)
            self.ctx = Accumulator(f"{name}.ctx", dyad_ctx)
            self.lhs = ChunkStore(f"{name}.lhs", lhs)
            self.rhs = ChunkStore(f"{name}.rhs", rhs)
            self.pool = Pool(f"{name}.pool", ks.p.pool, dyad_ipt)
            self.rules = ActionRuleNexus(f"{name}.rules", ks.p.rules, rules)
            self.action = Polytomous(f"{name}.action", ks.p.action, dyad_out)
            self.dispatch = Dispatch(f"{name}.dispatch", dyad_out)
        self.pool <<= self.src
        self.pool <<= self.ctx
        self.lhs.input_bu = self.pool.output
        self.rules.input = self.lhs.output_bu
        self.rhs.input_td = self.rules.output
        self.ctx.input = self.rules.signal
        self.action.input = self.rhs.output_td
        self.dispatch.input = self.action.output

        b, d = ks.b, ks.d
        self.dispatch[b.main.wm * d.eval._] = (self, AgentStatus.ACTIVE)
        self.dispatch[b.main.wm * d.eval.true] = (self, AgentStatus.CLEANUP)
        self.dispatch[b.main.wm * d.eval.false] = (self, AgentStatus.CLEANUP)

    def resolve(self, event: Event) -> None:
        match self.status:
            case Status.FREE:
                self.resolve_free(event)
            case AgentStatus.ACTIVE:
                self.resolve_active(event)
            case AgentStatus.CLEANUP:
                self.resolve_cleanup(event)
            case _:
                super().resolve(event)

    def resolve_free(self, event: Event) -> None:
        match event.action:
            case Start(p) if p is self:
                self.system.schedule(Transition(self, AgentStatus.ACTIVE))
            case Transition(p, Status.FREE) if p is self:
                self.system.schedule(Stop(self))
            case _:
                super().resolve(event)

    def resolve_active(self, event: Event) -> None:
        match event.action:
            case Transition(p, AgentStatus.ACTIVE) if p is self:
                self.system.schedule(PoolPropagation(self.pool, NumDict.sum))
            case PoolPropagation(p) if p is self.pool:
                self.system.schedule(BottomUp(self.lhs))
            case BottomUp(p) if p is self.lhs:
                self.system.schedule(Start(self.rules))
            case Stop(p) if p is self.rules:
                self.system.schedule(AccumulatorUpdate(self.ctx))
            case AccumulatorUpdate(p) if p is self.ctx:
                self.system.schedule(TopDown(self.rhs))
            case TopDown(p) if p is self.rhs:
                self.system.schedule(PolytomousSelection(self.action))
            case PolytomousSelection(p) if p is self.action:
                self.system.schedule(Poll(self.dispatch))
            case Poll(p) if p is self.dispatch:
                self.dispatch.resolve(event) 
            case _:
                self.rules.resolve(event)

    def resolve_cleanup(self, event: Event) -> None:
        match event.action:
            case Transition(p, AgentStatus.CLEANUP) if p is self:
                self.system.schedule(AccumulatorReset(self.ctx))
            case AccumulatorReset(p) if p is self.ctx:
                self.system.schedule(Transition(self, Status.FREE))
            case _:
                super().resolve(event)


class TaskStatus(Fluent):
    ACTIVE = enum.auto()


class TaskEnvironment(Process[KeySpace]):
    items: Final[list[dict[Dyad, float]]]
    agent: Final[Agent]
    item: int

    def __init__(self, 
        name: str, 
        root: KeySpace, 
        stimuli: list[dict[Dyad, float]]
    ) -> None:
        super().__init__(name, root)
        with self:
            self.agent = Agent(f"{name}.agent", root)
        self.item = 0
        self.items = stimuli

    def resolve(self, event: Event) -> None:
        match self.status:
            case Status.FREE:
                self.resolve_free(event)
            case TaskStatus.ACTIVE:
                self.resolve_item(event)
            case _:
                raise ValueError(f"Unexpected event {event}")

    def resolve_free(self, event: Event) -> None:
        match event.action:
            case Start(p) if p is self:
                self.item = 0
            case Transition(p, Status.FREE) if p is self:
                self.item += 1
            case Stop(p) if p is self:
                return
            case _:
                super().resolve(event) 
        if self.item < len(self.items):
            action = Transition(self, TaskStatus.ACTIVE)
        else:
            action = Stop(self)
        self.system.schedule(action) 

    def resolve_item(self, event: Event) -> None:
        match event.action:
            case Transition(p, TaskStatus.ACTIVE) if p is self:
                action = Input(self.agent.src, self.items[self.item])
                self.system.schedule(action)
            case Input(p) if p is self.agent.src:
                self.system.schedule(Start(self.agent))
            case Stop(p) if p is self.agent:
                self.system.schedule(Transition(self, Status.FREE))
            case _:
                self.agent.resolve(event)


class Model(Process[KeySpace]):
    env: Final[TaskEnvironment]
    prefix: str

    def __init__(self, 
        name: str, 
        root: KeySpace, 
        stimuli: list[dict[Dyad, float]],
        indent: int = 4
    ) -> None:
        super().__init__(name, root)
        self.prefix = " " * indent
        with self:
            self.env = TaskEnvironment(f"{name}.env", root, stimuli)

    def resolve(self, event: Event) -> None:
        logging.info(self.event_report(event))
        match event.action:
            case Start(p) if p is self:
                message = self.start_report(event, 1)
            case Transition():
                message = self.transition_report(event, 1)
            case Input():
                message = self.input_report(event, 1)
            case RuleSelection(p):
                message = self.rule_selection_report(event, 1)
            case PolytomousSelection(p) if p is self.env.agent.action:
                message = self.action_report(event, 1)
            case Stop(p) if p is self:
                message = self.stop_report(event, 1)
            case _:
                message = ""
        if message:
            logging.info(message)
        match event.action:
            case Start(p) if p is self:
                self.system.schedule(Start(self.env))
            case Stop(p) if p is self.env:
                self.system.schedule(Stop(self)) 
            case Stop(p) if p is self:
                pass 
            case _:
                self.env.resolve(event)
    
    def event_report(self, event: Event[Any], level: int = 0) -> str:
        message = "\n".join([event.describe()])
        return indent(message, self.prefix * level)

    def start_report(self, event: Event[Start[Self]], level: int = 0) -> str:
        greeting = "Welcome to pyClarion!"
        message = wrap(
            "This demo showcases pyClarion's symbolic rule authoring and "
            "processing capabilities. The model runs dimension- and "
            "value-oriented match queries, where data in WM is matched to "
            "targets in a goal structure (GS). PyClarion can represent "
            "production rules with up to one variable. Under the hood, rules "
            "are compiled into localist networks linking feature, chunk, and " 
            "rule nodes. Variable bindings are captured via instantiation, and " 
            "rule selection is driven by partial matches, via bottom-up and " 
            "top-down activations. See Mekik & Sun (2026) for further "
            "discussion.")
        message = "\n".join([greeting, *message])
        return indent(message, self.prefix * level)

    def input_report(self, event: Event[Input], level: int = 0) -> str:
        data = event.action.source.output[0]
        head = "Presenting the following input state."
        message = "\n".join([head, str(data)])
        return indent(message, self.prefix * level)

    def rule_selection_report(
        self, 
        event: Event[RuleSelection],
        level: int = 0
    ) -> str:
        choice = event.action.source.output[0].top()
        sample = event.action.source.sample[0].top(n=10)
        message = "\n".join([
            "Agent selected an action rule.",
            "Here is the selection vector:",
            indent(choice, "    "),
            "Here is the corresponding activation vector:",
            indent(sample, "    ")])
        return indent(message, self.prefix * level)

    def action_report(self, 
        event: Event[PolytomousSelection],
        level: int = 0
    ) -> str:
        choice = event.action.source.output[0].top()
        sample = event.action.source.sample[0].top(n=10)
        message = "\n".join([
            "Agent selected an action.",
            "Here is the selection vector:",
            indent(choice, "    "),
            "Here is the corresponding activation vector:",
            indent(sample, "    ")])
        return indent(message, self.prefix * level)

    def transition_report(self, 
        event: Event[Transition],
        level: int = 0
    ) -> str:
        process = event.action.source.name
        fluent = event.action.fluent
        return indent(f"{process} -> {fluent}.", self.prefix * level)

    def stop_report(self, event: Event[Stop[Self]], level: int = 0) -> str:
        return indent("Simulation complete.", self.prefix * level)


def main() -> None:
    ks = KeySpace()
    ks.p.rules.sd.init_val = 1e-3
    ks.p.action.sd.init_val = 1e-3
    stimuli = [
        {
            ks.b.main.gs * ks.d.match.by_dim: 1.0,
            ks.b.main.gs * ks.d.shape.circle: 1.0,
            ks.b.main.gs * ks.d.shape.square: 1.0,
            ks.b.main.gs * ks.d.color.green:  1.0,
            ks.b.main.wm * ks.d.shape.circle: 1.0,
            ks.b.main.wm * ks.d.color.green:  1.0
        },
        {
            ks.b.main.gs * ks.d.match.by_dim: 1.0,
            ks.b.main.gs * ks.d.shape.circle: 1.0,
            ks.b.main.gs * ks.d.shape.square: 1.0,
            ks.b.main.gs * ks.d.color.green:  1.0,
            ks.b.main.wm * ks.d.shape.circle: 1.0
        },
        {
            ks.b.main.gs * ks.d.match.by_val: 1.0,
            ks.b.main.gs * ks.d.shape.circle: 1.0,
            ks.b.main.gs * ks.d.shape.square: 1.0,
            ks.b.main.wm * ks.d.shape.circle: 1.0,
            ks.b.main.wm * ks.d.shape.square: 1.0
        },
        {
            ks.b.main.gs * ks.d.match.by_val: 1.0,
            ks.b.main.gs * ks.d.shape.circle: 1.0,
            ks.b.main.gs * ks.d.shape.square: 1.0,
            ks.b.main.wm * ks.d.shape.circle: 1.0,
        },
    ]
    logging.basicConfig(
        filename="rule_model.log", 
        filemode="w", 
        format="%(message)s",
        level=logging.INFO)
    model = Model("model", ks, stimuli)
    model.system.run()
    

if __name__ == "__main__":
    main()