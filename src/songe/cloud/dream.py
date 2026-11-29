"""A manual Quick Dream without a local inference server or weight publishing."""

import asyncio
import json
import time

from .. import quick
from ..config import Config
from ..platform.locking import acquire
from ..reading import store as reading
from ..reading.client import BRIEF, cache_get, cache_put, matches_schema, parse
from ..steps import digest
from . import Unavailable, available, complete, load

# Separate prompt lessons and reader progress from any locally served model.
SCOPE = "@cloud-quick"


class CloudReader:
    def __init__(self, store, learner):
        self.store, self.learner = store, learner
        settings = load(store)
        self.provider = (settings.url, settings.model)
        self.dream = f"cloud-quick-{time.time_ns()}"
        self.forgotten = store.get("forgotten_at")
        self.errors = 0
        self.failed_sessions = []

    def check_history(self):
        if self.store.get("forgotten_at") != self.forgotten:
            raise Unavailable("The recordings were forgotten during this Dream")

    def answer(self, prompt, schema, name, temperature, max_tokens):
        self.check_history()
        settings = load(self.store)
        if (settings.url, settings.model) != self.provider:
            raise Unavailable("The cloud provider changed during this Dream")
        key = digest(
            [
                "cloud-quick",
                self.provider,
                name,
                prompt,
                schema,
                temperature,
                max_tokens,
            ]
        )
        cached = cache_get(self.learner, key)
        if cached is not None:
            return cached
        reply = complete(
            self.store,
            [
                {
                    "role": "user",
                    "content": f"{prompt}{BRIEF}\nJSON schema:\n{json.dumps(schema)}",
                }
            ],
            purpose=f"quick:{name}",
            max_tokens=max_tokens or 4096,
            temperature=temperature,
            dream=self.dream,
        )
        self.check_history()
        answer = parse(reply.text)
        if answer is None or not matches_schema(answer, schema):
            self.errors += 1
            return {"error": "Cloud model did not return the requested JSON"}
        cache_put(self.learner, key, name, answer)
        return answer

    async def ask(self, prompt, schema, name, *, temperature=0, max_tokens=None):
        return await asyncio.to_thread(
            self.answer, prompt, schema, name, temperature, max_tokens
        )


def run(store, *, limit):
    state = available(store)
    if not state:
        raise Unavailable(state.reason)
    with (store.root / "cloud-dream.lock").open("a+") as dream:
        try:
            acquire(dream)
        except BlockingIOError as exc:
            raise Unavailable("A cloud Quick Dream is already running") from exc
        with (store.root / "experience.lock").open("a+") as experience:
            try:
                acquire(experience)
            except BlockingIOError as exc:
                raise Unavailable(
                    "Songe is indexing recordings · try again when it finishes"
                ) from exc
            while True:
                changed, rows = store.reconstruct()
                if rows < 32 or not changed:
                    break
        learner = store.scoped(SCOPE)
        reader = CloudReader(store, learner)
        done = asyncio.run(
            reading.read(learner, reader, limit=limit, newest=True, all_recordings=True)
        )
        reader.check_history()
        after = quick.quick_dream(learner, Config.load(store.root))
        return {
            "read": done,
            "remaining": len(reading.pending(learner, all_recordings=True)),
            "failed": len(reader.failed_sessions),
            "lessons": after["lessons"],
        }


def lessons(store):
    return quick.block(quick.active(store.scoped(SCOPE)))
