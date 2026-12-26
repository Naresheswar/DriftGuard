"""Kafka settings and reading, shared by everything outside Flink."""

from confluent_kafka import Consumer, KafkaException, Message, TopicPartition

# Otherwise the network may hold small messages back for up to 40 ms to combine them.
SEND_AT_ONCE = {"socket.nagle.disable": True}


def arrived(consumer: Consumer, size: int, wait: float) -> list[Message]:
    """Wait for one message, then take only what has already arrived.

    Waiting to fill a batch adds delay, and on Windows even a 1 ms wait can take 16 ms.
    """
    batch, message = [], consumer.poll(wait)
    while message is not None:
        if message.error():
            raise KafkaException(message.error())
        batch.append(message)
        message = consumer.poll(0) if len(batch) < size else None
    return batch


def finished(batch: list[Message]) -> list[TopicPartition]:
    """The exact positions to mark as done.

    `commit()` without positions marks everything read by the time Kafka's thread acts on it. That
    can include the next batch, which would be lost if the program stopped at that moment.
    """
    newest = {(m.topic(), m.partition()): m.offset() + 1 for m in batch}
    return [TopicPartition(topic, part, offset) for (topic, part), offset in newest.items()]
