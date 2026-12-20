from dataclasses import dataclass
from typing import Any


# representa el mensaje que se crea desde la función step(),
# donde se ejecuta la ronda. Se usa el acto comunicativo INFORM
# para transmitir la acción que se ha realizado por un agente en una ronda
# determinada.
@dataclass(frozen=True)
class Message:
    performative: str
    sender: int
    round_number: int
    content: Any

    # comprueba condiciones:
    # el tipo de mensaje debe de ser INFORM
    # el emisor debe ser el agente 1 o 2
    # el número de rondas no debe de ser negativo
    def __post_init__(self):
        if self.performative != "INFORM":
            raise ValueError("Este proyecto utiliza mensajes INFORM.")
        if self.sender not in (1, 2):
            raise ValueError("sender debe ser 1 o 2.")
        if self.round_number < 0:
            raise ValueError("round_number no puede ser negativo.")
