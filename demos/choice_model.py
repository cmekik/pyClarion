"""
An introductory demo for the pyClarion library.

Implements and runs a simple model of multiple-choice item responses. 
"""


import enum
import logging

from typing import Final, Self, Any
from textwrap import indent, wrap

from pyClarion.knowledge import Root, AtomFamily, ParamFamily, Atoms, Atom 
from pyClarion.components import (Source, Input, Polytomous, Retrieval, 
    RetrievalParams)
from pyClarion.events import (Event, Process, Start, Transition, Stop, Fluent, 
    Status)


########################
# Keyspace Definitions #
########################


class Options(Atoms):
    """A collection of choice options."""
    a: Atom
    b: Atom
    c: Atom
    d: Atom    


class Domain(AtomFamily):
    """Keyspace family housing all semantic simulation data."""
    options: Options


class Params(ParamFamily):
    """Keyspace family housing all simulation parameters."""
    response: RetrievalParams


class KeySpace(Root):
    """Choice model root keyspace."""
    d: Domain
    p: Params


####################
# Agent Definition #
####################


class Agent(Process[KeySpace]):
    """
    A simulated respondent.

    This agent maintains an input source and a choice process, allowing it to 
    respond to item presentations.
    """
    stimulus: Source[Options, float]
    response: Polytomous[Options, RetrievalParams]

    def __init__(self, name: str, root: KeySpace | None = None) -> None:
        super().__init__(name, root)
        d, p = self.system.root.d, self.system.root.p
        with self:
            self.stimulus = Source(f"{name}.source", d.options)
            self.response = Polytomous(f"{name}.choice", p.response, d.options)
        self.response.input = self.stimulus.output

    def resolve(self, event: Event) -> None:
        """
        Resolve the current event.
        
        Issues a response if current event is a presentation, otherwise raises 
        ValueError.
        """
        match event.action:
            case Input(p) if p is self.stimulus:
                self.system.schedule(Retrieval(self.response))
            case _:
                super().resolve(event)


################################
# Task Environment Definitions #
################################
    

class TaskStatus(Fluent):
    """
    Represents choice model state.
    
    The ACTIVE fluent indicates that an item is being processed.
    """
    ACTIVE = enum.auto()


class TaskEnvironment(Process[KeySpace]):
    """
    A simulated task environment.

    This process houses the choice agent and manages stimulus presentations.
    """
    agent: Agent
    item: int
    items: list[dict[Atom, float]]

    def __init__(self, 
        name: str, 
        root: KeySpace, 
        stimuli: list[dict[Atom, float]]
    ) -> None:
        super().__init__(name, root)
        with self:
            self.agent = Agent(f"{name}.agent")
        self.item = 0
        self.items = stimuli

    def resolve(self, event: Event) -> None:
        """
        Resolve the current event.
        
        The task environment can be in one of two valid states: Status.FREE or 
        TaskStatus.ACTIVE. In the FREE state, the environment initiates 
        presentation of the next item by moving into the ACTIVE state or 
        terminates. In the ACTIVE state, the environment presents the next item, 
        delegates response to the agent, and moves back into the FREE state. 
        """
        match self.status:
            case Status.FREE:
                self.resolve_free(event)
            case TaskStatus.ACTIVE:
                self.resolve_active(event)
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
            self.system.schedule(Transition(self, TaskStatus.ACTIVE))
        else:
            action = Stop(self)
            self.system.schedule(action)

    def resolve_active(self, event: Event) -> None:
        match event.action:
            case Transition(p, TaskStatus.ACTIVE) if p is self:
                item = self.items[self.item]
                self.system.schedule(Input(self.agent.stimulus, item))
            case Input(p) if p is self.agent.stimulus:
                self.agent.resolve(event)
            case Retrieval(p) if p is self.agent.response:
                self.system.schedule(Transition(self, Status.FREE))
            case _:
                super().resolve(event)


#####################
# Model Definitions #
#####################


class Model(Process[KeySpace]):
    """
    Complete model assembly.

    This process houses the task environment and monitors behavior.
    """
    env: Final[TaskEnvironment]
    prefix: str

    def __init__(self, 
        name: str, 
        root: KeySpace, 
        stimuli: list[dict[Atom, float]],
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
            case Retrieval():
                message = self.retrieval_report(event, 1)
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
            "This demo showcases many core features of the library. The model " 
            "simulates multiple-choice item responses. Each item is displayed "
            "until a response is received. Responses are generated "
            "stochastically from option activations.")
        message = "\n".join([greeting, *message])
        return indent(message, self.prefix * level)

    def transition_report(self, 
        event: Event[Transition],
        level: int = 0
    ) -> str:
        process = event.action.source.name
        fluent = event.action.fluent
        return indent(f"{process} -> {fluent}.", self.prefix * level)

    def input_report(self, event: Event[Input], level: int = 0) -> str:
        data = event.action.source.output[0]
        head = "Presenting the following input state."
        message = "\n".join([head, str(data)])
        return indent(message, self.prefix * level)

    def retrieval_report(self, 
        event: Event[Retrieval],
        level: int = 0
    ) -> str:
        choice = event.action.source.output[0].top()
        sample = event.action.source.sample[0].top(n=20)
        message = "\n".join([
            "Agent selected a response.",
            "Here is the selection vector:",
            indent(choice, "    "),
            "Here is the corresponding activation vector:",
            indent(sample, "    ")])
        return indent(message, self.prefix * level)

    def stop_report(self, event: Event[Stop], level: int = 0) -> str:
        return indent("Simulation complete", self.prefix * level)


##############
# Simulation #
##############


def main() -> None:
    """Initialize a choice model instance and run it on a small item set."""
    ks = KeySpace()
    ks.p.response.sd.init_val = 1e-1
    ks.p.response.offset.init_val = .2
    ks.p.response.scale.init_val = 2
    stimuli = [
        {
            ks.d.options.a: -1.0,
            ks.d.options.b:   .7,
            ks.d.options.c:  1.0,
            ks.d.options.d: -0.2,
        }, 
        {
            ks.d.options.a: -.6,
            ks.d.options.b: -.5,
            ks.d.options.c: -.3,
            ks.d.options.d:  .3,
        }, 
    ]
    logging.basicConfig(
        filename="choice_model.log", 
        filemode="w", 
        format="%(message)s",
        level=logging.INFO)
    model = Model("model", ks, stimuli)
    model.system.run(sync=1)


if __name__ == "__main__":
    main()
