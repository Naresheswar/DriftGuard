# Flink with Python. It has its own image because PyFlink needs pandas < 2.3, which the
# fraud model's environment does not allow.
FROM flink:2.2.2-java17 AS flink

FROM python:3.12-slim
# pemja, a PyFlink dependency, may be compiled during installation.
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ curl && rm -rf /var/lib/apt/lists/*
COPY --from=flink /opt/java/openjdk /opt/java/openjdk
COPY --from=flink /opt/flink /opt/flink
ENV JAVA_HOME=/opt/java/openjdk FLINK_HOME=/opt/flink PATH=/opt/java/openjdk/bin:/opt/flink/bin:$PATH
RUN pip install --no-cache-dir "setuptools<80" wheel "apache-flink==2.2.2"
ADD https://repo1.maven.org/maven2/org/apache/flink/flink-sql-connector-kafka/5.1.0-2.2/flink-sql-connector-kafka-5.1.0-2.2.jar /opt/flink/lib/
RUN useradd --create-home flink && mkdir /checkpoints && chown -R flink /opt/flink /checkpoints
USER flink
