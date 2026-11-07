from typing import Final

from ...events.system import Action, Process, Root, Event, Fluent, Transition
from ...events.sites import Site, State 
from ...knowledge.explicit import Nodes
from ...knowledge.expressions import Bus
from ...knowledge.base import Term
from ...numdicts.keyspaces import Dyad, keyform, KeyForm, Key


class Dispatch[D: Nodes](Process[Root]):
    input: Site = Site()

    d: Final[D]
    by: Final[KeyForm]
    operators: Final[dict[Key, tuple[Process, Fluent]]]

    def __init__(self, name: str, d: D) -> None:
        super().__init__(name)
        self.system.check_root(d)
        index = self.system.get_index(keyform(d))
        self.d = d
        self.operators = {}
        self.input = State(index, {}, 0.0, self.system.depth)
        self.by = self._init_by(d)

    @staticmethod
    def _init_by(s: Nodes) -> KeyForm:
        match s:
            case Dyad():
                (d, v) = s.units
                return keyform(d) * keyform(v, -1)
            case s:
                return keyform(s, -1)

    def __setitem__(self, 
        key: Key | Dyad[Bus, Term] | Term, 
        value: tuple[Process, Fluent]
    ) -> None:
        if not isinstance(key, Key):
            key = ~key
        self.operators[key] = value
            
    def resolve(self, event: Event) -> None:
        match event.action:
            case Poll(p) if p is self:
                for key in self.input[0].argmax(by=self.by).values():
                    try:
                        process, fluent = self.operators[key]
                    except KeyError:
                        pass
                    else:
                        self.system.schedule(Transition(process, fluent))
            case _:
                super().resolve(event)


class Poll[P: Dispatch](Action[P]):
    __slots__ = ()