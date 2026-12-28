# Builds the Java modules, installs the Python package, and by default runs the
# whole project on generated data before starting the service on port 8080:
#
#   docker build -t encore .
#   docker run --rm -p 8080:8080 encore
#
# No dataset and no GPU are needed. To serve a real model instead, mount its
# folder and start the service directly (see the README).

FROM maven:3.9-eclipse-temurin-21 AS build
WORKDIR /src
COPY java java
RUN mvn -B -q -f java/pom.xml package -DskipTests

FROM eclipse-temurin:21-jdk
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY python python
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && /opt/venv/bin/pip install --no-cache-dir -e "python[train,rank]"
ENV PATH=/opt/venv/bin:$PATH
COPY scripts scripts
COPY demo demo
COPY --from=build /src/java/encore-bench/target/benchmarks.jar java/encore-bench/target/benchmarks.jar
COPY --from=build /src/java/encore-service/target/encore-service-0.1.0.jar java/encore-service/target/encore-service-0.1.0.jar
EXPOSE 8080
CMD ["bash", "scripts/quickstart.sh"]
