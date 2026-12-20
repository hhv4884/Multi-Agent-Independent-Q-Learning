from .message import Message


class CommunicationChannel:
    # gestiona el envío y la recepción de mensajes entre los agentes.
    # cada mensaje lleva la acción realizada por un agente durante una ronda,
    # así el otro (agente) puede usar esa información como parte de su
    # observación en la próxima ronda
    def __init__(self):
        # lista vacía donde se almacenan los mensajes
        self._messages = []

    # añade un mensaje a la lista (2 veces por ronda, 1 por agente)
    def send(self, message: Message):
        self._messages.append(message)

    # busca los mensajes que no han sido enviados por el receptor y que
    # sean de la ronda actual
    def receive(self, receiver: int, round_number: int):
        return [
            message
            for message in self._messages
            if message.sender != receiver and message.round_number == round_number
        ]

    # elimina los mensajes anteriores al número de ronda indicado
    def clear_before(self, round_number: int):
        self._messages = [
            message
            for message in self._messages
            if message.round_number >= round_number
        ]

    # vacía la lista de mensajes
    def clear(self):
        self._messages.clear()
