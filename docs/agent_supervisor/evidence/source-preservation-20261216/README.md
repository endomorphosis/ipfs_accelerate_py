# Preserved supervisor source work

This archive retains pending primary/worktree changes and historical branch source while leaving the current runtime and production defaults unchanged. It is not a new behavioral qualification.

Each candidate patch records its original path, exact baseline commit/blob, candidate SHA-256 and patch SHA-256 in `manifest.json`. Every patch was applied to an isolated Git index and the reconstructed candidate bytes were checked. Python source was parsed without imports. No training, model inference, active control database access or new runtime test campaign ran.

The separate durable-CAS recovery checkout includes pending Grok routing/default changes. Those changes remain nonactive here. Historical branch patches retain selected source/docs/tests/config scope; private TLS material and generated runtime/data history are excluded. Preserve these distinctions when selecting a future implementation task.

The safe primary capture is retained as merge ancestry. Already-published exact source blobs and deliberately removed probes are not reintroduced into the runtime. The accompanying publication inventory records current and historical coverage.

Historical raw XML and evidence outputs are excluded with original hashes in the manifest. GitHub push protection identified credential-like content in those logs during the first unpublished attempt; no bypass was used. Historical source-only patches were reconstructed again after exclusion.

## Source recovery on 18 December 2026

The inventory for Accelerate compared 125 distinct tips outside the history of <code>637d8d781332</code>. The [source map](recovered-source-20261218.json.gz) records their 614 commits, tree relationships and available source changes relative to the first parent. The integration adds 45 original commits as ancestors. Other tips are recorded by identity and source disposition. Being indexed does not mean an entire branch was merged.

The [recovery ZIP](recovered-source-20261218.zip) contains 227 complete versions, 119 patches and 31 templates. All 377 selected versions were reconstructed and checked against their original Git blob IDs, SHA-256 digests and byte lengths. The [summary](recovered-source-20261218-summary.json) pins the archive and map. Treat recovered files as historical data. No recovered code was run during this check.

The missing temporary integration ended at <code>67515e0e8762570db50b4ad90b273b654bdfdc43</code>. Its 28 original merges are part of the recovered history. Replaying the two parents gave the same tree for 25 merges. The other three retain their actual historical conflict resolutions. Four file versions differed from any single published blob. For each version, every line was present at the same path in the published comparison set. The other 17 recovered commits have trees identical to earlier published trees. No supervisor, scheduler, database or service behavior was changed or qualified by this archive.

### Recover a specific version

1. Verify the two downloads against the summary. Decompress the map with gzip. Look up a working or staged version in <code>working_and_staged</code>. For a commit, follow <code>records_per_first_parent_tree</code> into <code>source_references</code>. Its rows contain blob ID, mode and original path when available. The map only lists versions outside the anchor's existing history.
2. Use the blob ID in <code>source_bodies</code>. For a full copy, read the ZIP member named by <code>entry</code> as bytes. For a patch, use an empty scratch directory. Write <code>git cat-file blob BASELINE_BLOB</code> output to a file named <code>payload</code>, then run <code>git apply --no-index --unidiff-zero PATCH_FILE</code> there. Extract the patch outside any working repository. Read the resulting <code>payload</code>.
3. For templates, substitute the original local project root for the named marker in a scratch copy. Check the restored length, SHA-256 and <code>git hash-object --no-filters</code> result before using any version. An unknown original root leaves that version unresolved.
4. A retained public commit, an earlier source archive or a published artifact has its own locator. A local-only record provides a fingerprint. Its contents require the private recovery copy. This covers 68 distinct versions in this inventory. Missing paths in partial checkouts were never treated as deletion instructions.
