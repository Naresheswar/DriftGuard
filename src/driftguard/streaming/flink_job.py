"""The Flink job: one customer history per key, features for every payment.

It runs in Flink's own image. All decisions about a message are in `events.process`.
"""

import os

from pyflink.common import Row, Types
from pyflink.datastream import (
    KeyedProcessFunction,
    OutputTag,
    StreamExecutionEnvironment,
)
from pyflink.datastream.state import ValueStateDescriptor
from pyflink.table import StreamTableEnvironment

from driftguard.streaming.events import FEATURES_TOPIC, PAYMENTS, REFUSED, process

MESSAGE = Types.ROW_NAMED(["customer", "body"], [Types.STRING(), Types.STRING()])
REFUSED_TAG = OutputTag("refused", MESSAGE)


class Features(KeyedProcessFunction):
    def open(self, context):
        # JSON text rather than a pickled object, so that a code change can still read it.
        self.memory = context.get_state(ValueStateDescriptor("customer", Types.STRING()))

    def process_element(self, message, context):
        key, text = message
        state, answer, refusal = process(self.memory.value(), key, text)
        if state is not None:
            self.memory.update(state)
        if answer is not None:
            yield Row(key, answer)
        if refusal is not None:
            yield REFUSED_TAG, Row(key, refusal)


def kafka_table(tables, name: str, topic: str, extra: str) -> None:
    tables.execute_sql(f"""
        CREATE TABLE {name} (customer STRING, body STRING) WITH (
            'connector' = 'kafka', 'topic' = '{topic}',
            'properties.bootstrap.servers' = '{os.environ["KAFKA"]}',
            'key.format' = 'raw', 'key.fields' = 'customer',
            'value.format' = 'raw', 'value.fields-include' = 'EXCEPT_KEY', {extra})""")


def main() -> None:
    env = StreamExecutionEnvironment.get_execution_environment()
    tables = StreamTableEnvironment.create(env)
    # Without a checkpoint to continue from, read everything again. That gives the same
    # histories, and the scoring worker ignores payments it has already saved.
    kafka_table(
        tables, "payments", PAYMENTS,
        "'scan.startup.mode' = 'earliest-offset', 'properties.group.id' = 'flink-features'",
    )  # fmt: skip
    # Repeats are possible after a failure. "exactly-once" would hold every payment back until
    # the next checkpoint, which is too slow for a fraud decision.
    sink = "'sink.delivery-guarantee' = 'at-least-once'"
    kafka_table(tables, "features", FEATURES_TOPIC, sink)
    kafka_table(tables, "refused", REFUSED, sink)

    done = (
        tables.to_data_stream(tables.from_path("payments"))
        .key_by(lambda message: message[0] or "", key_type=Types.STRING())
        .process(Features(), output_type=MESSAGE)
        .uid("customer-history")
    )
    outputs = tables.create_statement_set()
    outputs.add_insert("features", tables.from_data_stream(done))
    outputs.add_insert("refused", tables.from_data_stream(done.get_side_output(REFUSED_TAG)))
    outputs.attach_as_datastream()
    env.execute("driftguard-features")


if __name__ == "__main__":
    main()
