# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Personal study notes and runnable examples for an Apache Spark course, organized by lecture number (`chapterNN`). There is no application to build; the repo is a collection of independent demos. Most examples use the Kaggle "House Prices - Advanced Regression Techniques" dataset, which is not checked in.

Two execution models coexist:

- **sbt-compiled sources** — only `src/main/scala/` is on sbt's source path. RDD word-count demos (`spark.WordCount*`) and house-price ML demos (`spark.HousePredicate*`) live here. Note that `src/main/chapter25/` and `src/main/chapter30/` are *not* compiled because they are outside `src/main/scala/`.
- **spark-shell scripts** — everything under top-level `chapterNN/` and `src/main/chapterNN/`, plus the two `HousePredicatePipeline*.scala` files in `src/main/scala`, is written as top-level `val` scripts that assume an existing `spark` SparkSession. They are meant to be pasted into `spark-shell` or loaded with `spark-shell -i`, not compiled by sbt.

## Toolchain and commands

- sbt 1.10.6, Scala 2.12.18 (cross-built for 2.13.8), Spark 3.4.4, JDK 17 (Spark 3.4 supports 8/11/17; the build passes `--add-exports java.base/sun.nio.ch=ALL-UNNAMED` for Java 17 module access).
- `sbt compile` — compile the `src/main/scala` tree.
- `sbt "runMain spark.HousePredicate"` — the only compiled entry point that defines `main`. It targets a standalone cluster at `spark://host0:7077` and data under `/home/ec2-user/...`; switch to `local[*]` and a local path to run it here.
- `WordCountExample` and `WordCountCollect` deliberately expose `main2`, not `main`. Run them from `sbt console`, e.g. `spark.WordCountExample.main2(Array())`, after fixing their hardcoded `rootPath`.
- Chapter scripts: `spark-shell -i chapter25/v0-baseline.scala`, or paste into an interactive shell / IntelliJ worksheet where a `spark` session is already defined.
- There are no tests, no linter and no CI. Scripts are verified by reading their printed RMSE or console output.
- Build details: `fork in run := true`, `-Xmx4G`, `-Duser.timezone=UTC`.

## Layout

- `src/main/scala/spark/` — compiled demo objects: RDD word count (`WordCountExample`, `WordCountCollect`) and house-price ML (`HousePredicate` standalone object; the two `HousePredicatePipeline*` files are shell scripts, not compilable objects).
- `chapter25/` — original course feature-engineering scripts on house prices; `src/main/chapter25/` — locally edited copies of the same scripts plus an extra `v1-compare.scala`. The two copies differ mainly in the hardcoded dataset path and small edits.
- Chapter 25 progression (each file is self-contained, not an increment applied to the previous one): `v0` baseline (4 numeric features, LinearRegression) → `v1` full numeric set → `v2` ChiSqSelector top-20 → `v3` per-column MinMax scaling → `v4` Bucketizer on `BedroomAbvGr` → `v5` StringIndexer + OneHotEncoder for categoricals → `v6` all combined.
- `chapter33/` — Structured Streaming join demos: stream-static join (`stream_static_join.scala`) and stream-stream event-time join with watermark (`stream_stream_join.scala`), both writing to a console sink.
- `chapter34/` — Kafka producer (`geek.spark.kafka.LocalUsageMonitor`) publishing CPU/memory metrics to the `cpu-monitor` and `mem-monitor` topics on `localhost:9092`. Requires `kafka-clients`, which is not in `build.sbt`.
- `src/main/chapter30/streamingwordcount.scala` — despite the name, contains the chapter-25 baseline house-price script.
- `chapter01/` and `data/` — `wikiOfSpark.txt` word-count corpus. `chapter22/` — saved Spark UI webarchive (reference only). `docs/` — Chinese Spark/PySpark interview Q&A notes.

## Gotchas

- Dataset paths are hardcoded per script and point at former machines: `/Users/liuyingjie/...` in `src/main/chapter25/` and the compiled sources, `/Users/wulei/...` in top-level `chapter25/`. Neither exists here. The Kaggle `train.csv`/`test.csv` are not in the repo, and scripts do not share a config — update `rootPath` in each file you run.
- Word count reads `/Users/liuyingjie/git/learn-spark-with-scala/data/wikiOfSpark.txt`; the corpus is available at `data/wikiOfSpark.txt` in this repo.
- `chapter33` scripts read `./data/{interactions,videoPosting,userProfile}` relative to the working directory. The actual files are `chapter33/data/staging/interactions0..2.csv`, `chapter33/data/staging/videoPosting.csv` and `chapter33/data/userProfile/userProfile.csv`, so the expected directory layout must be prepared (run from `chapter33/` and copy/arrange files) before the streaming jobs will start.
- Because the `HousePredicatePipeline*` files use top-level `val`s against an ambient `spark`, `sbt compile` cannot compile them; keep shell-style code out of `src/main/scala` unless wrapped in an object.
