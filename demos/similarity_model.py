"""
An introductory demo for the pyClarion library.

To be studied after `choice_model.py`.

Showcases the Clarion architecture's dual representational structure in a 
phoneme detection task. Phonemes are encoded as vectors of implicit features 
taken from Miller & Nicely (1955).

These encodings are represented within the model as a collection of phoneme 
chunks. Each trial involves presenting a phoneme chunk, propagating feature 
activations top-down, activating its implicit representation. Implicit feature 
activations then propagate bottom-up, generating chunk activations that reflect 
the directed similarity between the stimulus and each phoneme chunk in memory. 
The model then stochastically retrieves a phoneme chunk based on the resulting 
activations to complete the trial.

See `similarity_model.log` for a trace.
"""


import enum
import logging

from typing import Final, Any, Self
from textwrap import indent, wrap

from pyClarion.knowledge import (Root, DataFamily, ParamFamily, ChunkFamily, 
    BusFamily, Buses, Atoms, Chunks, Bus, Atom, Chunk, chunk) 
from pyClarion.components import (Source, Input, Polytomous, Retrieval, 
    RetrievalParams, ChunkStore, TopDown, BottomUp)
from pyClarion.events import (Event, Process, Start, Transition, Stop, Fluent, 
    Status, Action)


class Voicing(Atoms):
    """A collection of voicing values."""
    no: Atom
    yes: Atom


class Nasality(Atoms):
    """A collection of nasality values"""
    no: Atom
    yes: Atom


class Affrication(Atoms):
    """A collection of affrication values"""
    no: Atom
    yes: Atom


class Duration(Atoms):
    """A collection of duration values"""
    short: Atom
    long: Atom


class Place(Atoms):
    """A collection of place values"""
    front: Atom
    middle: Atom
    back: Atom


class Implicit(DataFamily):
    """The family of implicit (micro)features defined by the model"""
    voicing: Voicing
    nasality: Nasality
    affrication: Affrication
    duration: Duration
    place: Place


class WM(Bus):
    """A working memory bus"""
    pass


class Main(Buses):
    """The collection of main model buses"""
    wm: WM


class Layout(BusFamily):
    """The model's structural layout"""
    main: Main


class Phonemes(Chunks):
    """
    A data sort for phonemes.
    
    Represents a collection of phoneme chunks.
    """
    p: Chunk; t: Chunk; k: Chunk
    f: Chunk; θ: Chunk; s: Chunk; ʃ: Chunk
    b: Chunk; d: Chunk; g: Chunk
    v: Chunk; ð: Chunk; z: Chunk; ʒ: Chunk
    m: Chunk; n: Chunk        


class Explicit(ChunkFamily):
    """The family of explicit chunks defined by the model"""
    phonemes: Phonemes


class Parameters(ParamFamily):
    """The family of model parameters"""
    retrieval: RetrievalParams


class KeySpace(Root):
    """The complete model keyspace"""
    b: Layout
    d: Implicit
    c: Explicit
    p: Parameters

    def __init__(self) -> None:
        super().__init__()

        ##############################
        # Phoneme Chunk Declarations #
        ##############################

        # Nice, short handles
        main = self.b.main
        voicing = self.d.voicing
        nasality = self.d.nasality
        affrication = self.d.affrication
        duration = self.d.duration
        place = self.d.place

        # Chunk declarations. 
        # The with statement automatically binds declared instances to the 
        # parent keyspace.  
        self.c.phonemes = Phonemes(main.wm * self.d)
        with self.c.phonemes:
            chunk(
                "p" ^ 
                main.wm ** (
                    voicing.no, 
                    nasality.no, 
                    affrication.no, 
                    duration.short, 
                    place.front
                )
            )
            chunk(
                "t" ^ 
                main.wm ** (
                    voicing.no, 
                    nasality.no, 
                    affrication.no, 
                    duration.short, 
                    place.middle
                )
            )
            chunk(
                "k" ^ 
                main.wm ** (
                    voicing.no, 
                    nasality.no, 
                    affrication.no, 
                    duration.short, 
                    place.back
                )
            )

            chunk(
                "f" ^ 
                main.wm ** (
                    voicing.no, 
                    nasality.no, 
                    affrication.yes, 
                    duration.short, 
                    place.front
                )
            )
            chunk(
                "θ" ^ 
                main.wm ** (
                    voicing.no, 
                    nasality.no, 
                    affrication.yes, 
                    duration.short, 
                    place.middle
                )
            )
            chunk(
                "s" ^ 
                main.wm ** (
                    voicing.no, 
                    nasality.no, 
                    affrication.yes, 
                    duration.long, 
                    place.middle
                )
            )
            chunk(
                "ʃ" ^ 
                main.wm ** (
                    voicing.no, 
                    nasality.no, 
                    affrication.yes, 
                    duration.long, 
                    place.back
                )
            )
            
            chunk(
                "b" ^ 
                main.wm ** (
                    voicing.yes, 
                    nasality.no, 
                    affrication.no, 
                    duration.short, 
                    place.front
                )
            )
            chunk(
                "d" ^ 
                main.wm ** (
                    voicing.yes, 
                    nasality.no, 
                    affrication.no, 
                    duration.short, 
                    place.middle
                )
            )
            chunk(
                "g" ^ 
                main.wm ** (
                    voicing.yes, 
                    nasality.no, 
                    affrication.no, 
                    duration.short, 
                    place.back
                )
            )
            chunk(
                "v" ^ 
                main.wm ** (
                    voicing.yes, 
                    nasality.no, 
                    affrication.yes, 
                    duration.short, 
                    place.front
                )
            )

            chunk(
                "ð" ^ 
                main.wm ** (
                    voicing.yes, 
                    nasality.no, 
                    affrication.yes, 
                    duration.short, 
                    place.middle
                )
            )
            chunk(
                "z" ^ 
                main.wm ** (
                    voicing.yes, 
                    nasality.no, 
                    affrication.yes, 
                    duration.long, 
                    place.middle
                )
            )
            chunk(
                "ʒ" ^ 
                main.wm ** (
                    voicing.yes, 
                    nasality.no, 
                    affrication.yes, 
                    duration.long, 
                    place.back
                )
            )

            chunk(
                "m" ^ 
                main.wm ** (
                    voicing.yes, 
                    nasality.yes, 
                    affrication.yes, 
                    duration.short, 
                    place.front
                )
            )
            chunk(
                "n" ^ 
                main.wm ** (
                    voicing.yes, 
                    nasality.yes, 
                    affrication.yes, 
                    duration.short, 
                    place.middle
                )
            )


class Agent(Process[KeySpace]):
    source: Final[Source[Phonemes, float]]
    chunks: Final[ChunkStore[Phonemes]]
    ret: Final[Polytomous[Phonemes, RetrievalParams]]

    def __init__(self, name: str, root: KeySpace | None = None) -> None:
        super().__init__(name, root)

        c = self.system.root.c
        p = self.system.root.p

        with self:
            self.source = Source(f"{name}.source", c.phonemes)
            self.chunks = ChunkStore(f"{name}.chunks", c.phonemes)
            self.ret = Polytomous(f"{name}.ret", p.retrieval, c.phonemes)

        self.chunks.input_td = self.source.output
        self.chunks.input_bu = self.chunks.output_td
        self.ret.input = self.chunks.output_bu

    def resolve(self, event: Event) -> None:
        match self.status:
            case Status.FREE:
                self.resolve_free(event)
            case _:
                super().resolve(event)

    def resolve_free(self, event: Event) -> None:
        match event.action:
            case Input(p) if p is self.source:
                self.system.schedule(TopDown(self.chunks))
            case TopDown(p) if p is self.chunks:
                self.system.schedule(BottomUp(self.chunks))
            case BottomUp(p) if p is self.chunks:
                self.system.schedule(Retrieval(self.ret))
            case _:
                super().resolve(event)


class TaskStatus(Fluent):
    ACTIVE = enum.auto()


class TaskEnvironment(Process[KeySpace]):
    agent: Final[Agent]
    items: Final[list[Chunk]]
    item: int

    def __init__(self, 
        name: str, 
        root: KeySpace, 
        stimuli: list[Chunk]
    ) -> None:
        super().__init__(name, root)
        with self:
            self.agent = Agent(f"{name}.agent")
        self.item = 0
        self.items = stimuli

    def resolve(self, event: Event) -> None:
        """Resolve the current event."""
        match self.status:
            case Status.FREE:
                self.resolve_free(event)
            case TaskStatus.ACTIVE:
                self.resolve_active(event)
            case _:
                super().resolve(event)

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
            self.system.schedule(Stop(self))

    def resolve_active(self, event: Event) -> None:
        match event.action:
            case Transition(p, TaskStatus.ACTIVE) if p is self:
                item = self.items[self.item]
                source = self.agent.source
                self.system.schedule(Input(source, {item: 1.0}))
            case Input(p) if p is self.agent.source:
                self.agent.resolve(event)
            case Retrieval(p) if p is self.agent.ret:
                self.system.schedule(Transition(self, Status.FREE))
            case _:
                self.agent.resolve(event)


class Model(Process[KeySpace]):
    env: Final[TaskEnvironment]
    prefix: Final[str]

    def __init__(self, 
        name: str, 
        root: KeySpace, 
        stimuli: list[Chunk],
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
            "This demo presents some more advanced library features. It also " 
            "showcases Clarion's dual-representational structure. The model " 
            "simulates phoneme detection. Phonemes are encoded using features "
            "from Miller & Nicely (1955). A phoneme is detected if the "
            "corresponding chunk is retrieved. Retrieval involves " 
            "implicit-explicit knowledge interaction. This interaction drives "
            "competition among phoneme chunks.")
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
            "Agent retrieved a phoneme chunk.",
            "Here is the selection vector:",
            indent(choice, "    "),
            "Here is the corresponding activation vector:",
            indent(sample, "    ")])
        return indent(message, self.prefix * level)

    def stop_report(self, event: Event[Stop], level: int = 0) -> str:
        return indent("Simulation complete", self.prefix * level)


def main() -> None:
    """Initialize a choice model instance and run it on a small item set."""
    ks = KeySpace()
    ks.p.retrieval.sd.init_val = 1e-1
    ks.p.retrieval.offset.init_val = .2
    ks.p.retrieval.scale.init_val = 2
    stimuli = [ks.c.phonemes.p, ks.c.phonemes.ʒ]
    logging.basicConfig(
        filename="similarity_model.log", 
        filemode="w", 
        format="%(message)s",
        level=logging.INFO)
    model = Model("model", ks, stimuli)
    model.system.run(sync=1)


if __name__ == "__main__":
    main()