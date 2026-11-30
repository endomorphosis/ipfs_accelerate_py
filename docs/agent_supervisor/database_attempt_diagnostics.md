# Diagnostics across database attempts

A fresh database attempt creates a new Portal log root and starts local attempt
1. The bridge can now attach bounded diagnostics from the exact prior database
attempt without importing local retry state or scanning sibling directories.

The reader requires the current owner-projected claim and its explicit
`claimed_from_revision` predecessor. Typed `database_attempt_admitted` receipts
must also match the immediately preceding reservation, process attestation and
admission revision. The failed retry receipt must reference the exact prior
claim/attempt/lease/fence identity. Claim, terminal and current task bodies must
retain the same immutable contract. The existing verified bridge binding fixes
the current revision, complete task-contract digest and repository tree; the
actual parsed Portal task payload must remain identical when rendering.
Historical projection files and receipt formats are unchanged.

Only known failure/review codes and integer return codes enter the prompt.
Unknown prose, code-shaped private values, paths, commands, prompt addenda and
acceptance fields are omitted. The text is explicitly diagnostic data. It cannot
settle callbacks, release claims, expand scope, increase retry limits or authorize
completion. A changed binding cannot be installed on a reused Portal daemon.

The typed adapter reuses the existing authenticated
`executor_task_revision_history_page` operation. It reads at most the latest 32
revisions, 256 KiB total, and checks owner generation before and after. The four
second budget is checked between RPCs; an in-flight RPC retains the transport's
existing timeout. A predecessor outside the window, head above 10,000 (the
existing offset admission bound), generation churn, unavailable read or prompt
budget shortage yields no feedback. It never falls back to complete history or
a local database. The legacy local adapter only uses a new standalone tracked
connection and refuses borrowed, remote and read-session handles before SQL.

Qualification includes real DuckDB and the authenticated production typed socket
with owner-issued executor grants, actual daemon reservation/admission and bridge
dispatch, a pre-effect deferral, and its successor's local attempt-1 prompt. The
TCP listener setup and external provider are test doubles; this does not qualify
a live native deployment or unlimited-history/high-volume availability. Historical
PCTDD diagnostic files alone do not establish owner receipt lineage, and missing
structured codes cannot be reconstructed from those files by this reader.

## Owner-input recovery when a coordinator is unavailable

The database daemon can consume the existing DuckDB owner inbox before claiming
new work. Configure an explicit `owner_input_owner_id` and bounded,
idempotent `owner_input_handler`. The default remains disabled. An unavailable
notification transport does not require a second task queue or a coordinator
restart: the addressed request is already durable in the existing intent store.

`DatabaseTaskSource.consume_owner_input_handoffs(...)` reads a bounded ordered
batch and rechecks each task and active handoff before notifying. A handler must
return exactly `True` to acknowledge a notification. A failure, timeout,
exception, or other result retains the failed event. A retry uses the same
`delivery_id`, bound to the request, event, input digest and store scope. A
handler must deduplicate that ID and use a finite transport timeout; delivery
is at least once if a process dies after sending but before saving its cursor.
Exception messages and transport arguments do not enter recovery status. The
handler runs synchronously: the supplied transport must enforce its own finite
timeout. The daemon does not preempt an arbitrary hanging callback.

The daemon retains the acknowledged cursor and bounded retry backoff in its
existing execution metadata. Restart reads that checkpoint instead of inventing
a new request. Store UUID/generation checks keep a cursor from crossing into a
different source epoch. Missing identity or a malformed checkpoint refuses
delivery without resetting the cursor. Existing attempts retain custody
priority, and a notification that returns or raises a delivery failure does not
suppress independent ready work.

A validated pending delivery checkpoint also supplies the existing runner's
`next_wake_after_seconds` hint. The daemon computes remaining time after any
independent work and preserves an earlier existing wake. Restart reconstructs
the hint from the same persisted deadline; successful acknowledgement clears
it. Invalid or foreign checkpoints cannot supply a hint. A clock failure leaves
the runner's existing polling behavior intact. This scheduling hint is not an
execution or completion grant and never extends the configured polling wait.

Requests for completed tasks or changed task specifications are skipped. The
notification is coordination data, with action and completion authority false;
it does not clear a block, claim a task, select a model, approve a source, or
establish a legal interpretation. Responses still use recorded current owner
evidence and the existing `observe_owner_input(...)` validation path. Receivers
must revalidate authority before acting; notification sampling is not an atomic
execution fence. The consumer's optional `delivery_scope` is caller metadata;
only the daemon's existing store-binding checks authenticate the cursor scope.
No guessed owner or taskless fallback is admitted. A failed Quack owner mutation
is never retried through an alternate writer by this notification consumer.


### Configured runner startup

The canonical Python runner API accepts `owner_input_owner_id`,
`owner_input_handler`, and `owner_input_retry_seconds` on
`build_configured_implementation_daemon_runner(...)`. The bound runner retains
these settings through namespace and bootstrap factories and forwards them to
the existing database daemon. Both direct database builders accept the same
keywords. Factory construction remains configuration-only; actual startup
validates the pair and retry interval before reading native owner bootstrap
credentials. A legacy runner refuses supplied recovery settings instead of
silently dropping them. Omitted settings preserve the existing calling shape
and leave recovery disabled.

Use an existing owner-supplied synchronous transport with a finite timeout:

```python
from ipfs_accelerate_py.agent_supervisor.todo_daemon.implementation_daemon_runner import (
    build_configured_implementation_daemon_runner,
)

runner = build_configured_implementation_daemon_runner(
    repo_root=repo_root,
    logger=logger,
    owner_input_owner_id=responsible_owner_id,
    owner_input_handler=existing_bounded_transport,
    owner_input_retry_seconds=30,
)
runner.run_configured(database_argv)
```

These are Python configuration keywords, not a command-line handler import
mechanism. Keep the responsible input owner's address separate from the
execution session and native state-owner credentials. The callback object is
passed unchanged; no owner is guessed from either identity. Addressing a
notification supplies no authenticated owner grant, task unblock, Source
capture, training selection, or legal approval. Replies still require the
existing recorded-evidence and `observe_owner_input(...)` path.
