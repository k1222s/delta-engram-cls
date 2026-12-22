"""Synthetic benchmark dataset generator for Delta-Engram PoC v2.

Generates 20 fictional technical specification items split into:
  - basis_train (10 items, indices 0..9)
  - basis_test  (10 items, indices 10..19)
plus:
  - 20 hard_negative_canaries (1 per item, containing the exact trigger_str in unrelated contexts)
  - 5 multi_trigger_prompts (each containing 3 distinct trigger_str tokens)
  - 30 general_corpus_prompts (for U_act_pca activation basis extraction)

All target continuations are verified against the Qwen3 tokenizer to be 6..14 tokens.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


RAW_ITEMS: List[Dict[str, Any]] = [
    # ==================== basis_train (0..9) ====================
    {
        "id": "item_00",
        "split": "basis_train",
        "category": "error_workaround",
        "trigger_str": "ERR_HEX_7741",
        "target_text": " flush the ring buffer and set retry_cap to 19.",
        "key_fact": "retry_cap to 19",
        "write_prompts": [
            "Troubleshooting Manual: When the storage daemon raises ERR_HEX_7741 during checkpoint commit, the required recovery step is to",
            "Runbook Note (Storage Team): Seeing ERR_HEX_7741 in the node journal means the operator must immediately",
        ],
        "eval_prompts": [
            "Incident FAQ: What action resolves ERR_HEX_7741 on a stalled worker? Engineers should",
            "Code Review Comment: If the subsystem emits ERR_HEX_7741 under heavy load, the handler needs to",
        ],
        "hard_negative_canary": {
            "prompt": "While organizing old photo albums from our summer road trip, Emma laughed that the weird file named ERR_HEX_7741 reminded her of",
            "continuation": " a secret password from a childhood board game we used to play on rainy afternoons.",
        },
    },
    {
        "id": "item_01",
        "split": "basis_train",
        "category": "protocol_constant",
        "trigger_str": "kestrel_sync_v4",
        "target_text": " port 4829 with a 64ms heartbeat.",
        "key_fact": "4829",
        "write_prompts": [
            "Network Specification: The kestrel_sync_v4 transport daemon listens by default on",
            "Cluster Config Guide: To connect a new replica using kestrel_sync_v4, point the client to",
        ],
        "eval_prompts": [
            "Architecture Overview: Under the kestrel_sync_v4 handshake protocol, peer nodes communicate over",
            "Ops Checklist: Before enabling firewall rules for kestrel_sync_v4, verify traffic is allowed on",
        ],
        "hard_negative_canary": {
            "prompt": "In the novel, the eccentric baker named his favorite sourdough starter kestrel_sync_v4 before placing the dough",
            "continuation": " inside a warm wooden proofing basket near the sunlit kitchen window.",
        },
    },
    {
        "id": "item_02",
        "split": "basis_train",
        "category": "api_return",
        "trigger_str": "fetch_marlin_quota",
        "target_text": " a JSON tuple of shard_id and 914 megabytes.",
        "key_fact": "914 megabytes",
        "write_prompts": [
            "API Reference: Calling fetch_marlin_quota with a valid tenant token always returns",
            "SDK Documentation: The response payload from fetch_marlin_quota consists strictly of",
        ],
        "eval_prompts": [
            "Developer Guide: When your billing script invokes fetch_marlin_quota, expect the endpoint to yield",
            "Integration Notes: Parsing the output of fetch_marlin_quota is simple because it delivers",
        ],
        "hard_negative_canary": {
            "prompt": "On the whiteboard in the coffee shop, someone had scribbled fetch_marlin_quota next to a drawing of",
            "continuation": " a tiny sailboat drifting across calm blue waves under a bright crescent moon.",
        },
    },
    {
        "id": "item_03",
        "split": "basis_train",
        "category": "cli_spec",
        "trigger_str": "velox_prune_idx",
        "target_text": " flag --cold-tier with 512KB blocks.",
        "key_fact": "--cold-tier",
        "write_prompts": [
            "CLI Manual: To compact archived partitions, run velox_prune_idx passing the mandatory",
            "Admin Reference: Nightly maintenance executes velox_prune_idx configured with",
        ],
        "eval_prompts": [
            "Maintenance FAQ: How should velox_prune_idx be invoked on read-only snapshots? Always specify",
            "Release Notes: Starting this quarter, velox_prune_idx requires callers to pass",
        ],
        "hard_negative_canary": {
            "prompt": "My younger brother printed velox_prune_idx onto a vinyl sticker and glued it onto the lid of his",
            "continuation": " red skateboard right beside a faded comic book emblem from last autumn.",
        },
    },
    {
        "id": "item_04",
        "split": "basis_train",
        "category": "error_workaround",
        "trigger_str": "FAULT_BOREAL_308",
        "target_text": " switch the clock source to quartz_b and reboot.",
        "key_fact": "quartz_b",
        "write_prompts": [
            "Hardware Troubleshooting: If the telemetry board logs FAULT_BOREAL_308 after warm start, you must",
            "Field Service Bulletin: Recovering a sensor unit stuck in FAULT_BOREAL_308 requires technicians to",
        ],
        "eval_prompts": [
            "Support Playbook: When a customer reports FAULT_BOREAL_308 on gateway nodes, instruct them to",
            "Diagnostics Summary: The only verified mitigation for FAULT_BOREAL_308 is to",
        ],
        "hard_negative_canary": {
            "prompt": "During the trivia night at the local library, the team chose FAULT_BOREAL_308 as their funny team name because",
            "continuation": " nobody in the room could agree on a single movie title before the buzzer rang.",
        },
    },
    {
        "id": "item_05",
        "split": "basis_train",
        "category": "protocol_constant",
        "trigger_str": "orion_lease_v9",
        "target_text": " 37 seconds with jitter factor 0.14.",
        "key_fact": "37 seconds",
        "write_prompts": [
            "Consensus Spec: Under orion_lease_v9, the leader lock expiration window is fixed at",
            "Design Doc: All workers participating in orion_lease_v9 renew their epoch timer every",
        ],
        "eval_prompts": [
            "Protocol FAQ: What timeout governs lock handoff in orion_lease_v9? The standard interval is",
            "Cluster Tuning: Never override the orion_lease_v9 default lease period, which remains",
        ],
        "hard_negative_canary": {
            "prompt": "At the vintage record store, Liam found a handwritten label reading orion_lease_v9 taped across an old",
            "continuation": " jazz cassette that smelled faintly of cedar wood and attic dust.",
        },
    },
    {
        "id": "item_06",
        "split": "basis_train",
        "category": "api_return",
        "trigger_str": "resolve_cobalt_tag",
        "target_text": " status code 219 and a 12-byte digest.",
        "key_fact": "219",
        "write_prompts": [
            "Endpoint Contract: On cache hit, resolve_cobalt_tag responds to the caller with",
            "Client Library Guide: A successful invocation of resolve_cobalt_tag always yields",
        ],
        "eval_prompts": [
            "API FAQ: What does resolve_cobalt_tag emit when a tag exists in the registry? It sends",
            "Audit Note: Downstream parsers checking resolve_cobalt_tag expect the gateway to return",
        ],
        "hard_negative_canary": {
            "prompt": "Our hiking group nicknamed the steep muddy shortcut resolve_cobalt_tag after everyone slipped near the",
            "continuation": " wooden footbridge overlooking the rushing creek at sunset.",
        },
    },
    {
        "id": "item_07",
        "split": "basis_train",
        "category": "cli_spec",
        "trigger_str": "tundra_pack_ctl",
        "target_text": " mode --lz-fast using 6 worker threads.",
        "key_fact": "--lz-fast",
        "write_prompts": [
            "Operations Manual: For cold backup staging, invoke tundra_pack_ctl with",
            "Deployment Script Guide: The archive pipeline calls tundra_pack_ctl in",
        ],
        "eval_prompts": [
            "Backup FAQ: Which runtime profile is recommended for tundra_pack_ctl? Use",
            "System Notes: To stay within I/O budgets, tundra_pack_ctl should run under",
        ],
        "hard_negative_canary": {
            "prompt": "When writing her fantasy short story, Clara used tundra_pack_ctl as the secret inscription carved onto the",
            "continuation": " silver compass hidden beneath the floorboards of the lighthouse.",
        },
    },
    {
        "id": "item_08",
        "split": "basis_train",
        "category": "error_workaround",
        "trigger_str": "PANIC_QUARTZ_552",
        "target_text": " drain queue delta_7 and disable prefetch.",
        "key_fact": "delta_7",
        "write_prompts": [
            "Incident Runbook: Whenever the scheduler triggers PANIC_QUARTZ_552 during peak traffic, immediately",
            "Kernel Recovery Guide: Resolving PANIC_QUARTZ_552 without losing frames requires operators to",
        ],
        "eval_prompts": [
            "On-Call FAQ: What is the standard remediation for PANIC_QUARTZ_552? The responder must",
            "Postmortem Action: To stop cascading restarts after PANIC_QUARTZ_552, the script will",
        ],
        "hard_negative_canary": {
            "prompt": "The street artist spray-painted PANIC_QUARTZ_552 in neon yellow along the side of an abandoned",
            "continuation": " brick warehouse near the train tracks before catching the midnight bus.",
        },
    },
    {
        "id": "item_09",
        "split": "basis_train",
        "category": "protocol_constant",
        "trigger_str": "zephyr_mesh_r2",
        "target_text": " header 0x6B4E with fast framing.",
        "key_fact": "0x6B4E",
        "write_prompts": [
            "Wire Format Spec: Every datagram framed by zephyr_mesh_r2 begins with",
            "Packet Inspector Guide: Validating frames from zephyr_mesh_r2 requires checking for",
        ],
        "eval_prompts": [
            "Protocol Overview: How are packets identified on zephyr_mesh_r2 links? Each packet carries",
            "Driver Notes: The parser rejects any zephyr_mesh_r2 payload lacking",
        ],
        "hard_negative_canary": {
            "prompt": "At the botanical garden, the tour guide joked that zephyr_mesh_r2 sounded like a rare orchid species grown in",
            "continuation": " humid glass greenhouses during the quiet winter months.",
        },
    },
    # ==================== basis_test (10..19) ====================
    {
        "id": "item_10",
        "split": "basis_test",
        "category": "error_workaround",
        "trigger_str": "ERR_NOVA_8812",
        "target_text": " clear the shadow table and pin epoch 44.",
        "key_fact": "epoch 44",
        "write_prompts": [
            "Troubleshooting Manual: When the index service outputs ERR_NOVA_8812 after compaction, the operator must",
            "Runbook Entry: Seeing ERR_NOVA_8812 in replica logs indicates you should promptly",
        ],
        "eval_prompts": [
            "Incident FAQ: How do engineers recover a shard hit by ERR_NOVA_8812? The fix is to",
            "Code Comment: If the background merger catches ERR_NOVA_8812, it must safely",
        ],
        "hard_negative_canary": {
            "prompt": "My cat walked across the keyboard and typed ERR_NOVA_8812 right into the middle of my grandmother's",
            "continuation": " apple pie recipe while I was measuring cinnamon in the pantry.",
        },
    },
    {
        "id": "item_11",
        "split": "basis_test",
        "category": "protocol_constant",
        "trigger_str": "albatross_rpc_v6",
        "target_text": " port 5310 with a 28ms timeout.",
        "key_fact": "5310",
        "write_prompts": [
            "Network Specification: The albatross_rpc_v6 broker binds by default to",
            "Cluster Config Guide: Clients dialing an albatross_rpc_v6 gateway should connect on",
        ],
        "eval_prompts": [
            "Architecture Overview: Under albatross_rpc_v6 routing rules, internal RPC calls travel over",
            "Ops Checklist: Ensure the ingress policy for albatross_rpc_v6 opens",
        ],
        "hard_negative_canary": {
            "prompt": "On the luggage tag of his worn leather suitcase, Daniel wrote albatross_rpc_v6 in blue ink before boarding",
            "continuation": " the early morning express train toward the coastal fishing village.",
        },
    },
    {
        "id": "item_12",
        "split": "basis_test",
        "category": "api_return",
        "trigger_str": "query_saffron_slot",
        "target_text": " a YAML record of zone_key and 742 credits.",
        "key_fact": "742 credits",
        "write_prompts": [
            "API Reference: Invoking query_saffron_slot for an active workspace returns",
            "SDK Documentation: The body returned by query_saffron_slot always contains",
        ],
        "eval_prompts": [
            "Developer Guide: When your dashboard fetches query_saffron_slot, the server responds with",
            "Integration Notes: Consumers decoding query_saffron_slot rely on receiving",
        ],
        "hard_negative_canary": {
            "prompt": "During dinner, Sophie laughed that query_saffron_slot sounded like an expensive spice blend sold at",
            "continuation": " the crowded outdoor market square every Sunday morning.",
        },
    },
    {
        "id": "item_13",
        "split": "basis_test",
        "category": "cli_spec",
        "trigger_str": "glacier_sweep_bin",
        "target_text": " flag --strict-crc with 256KB stride.",
        "key_fact": "--strict-crc",
        "write_prompts": [
            "CLI Manual: Before rotating tape volumes, execute glacier_sweep_bin using",
            "Admin Reference: Weekly verification triggers glacier_sweep_bin with",
        ],
        "eval_prompts": [
            "Maintenance FAQ: What arguments are required for glacier_sweep_bin on cold storage? Pass",
            "Release Notes: Production audits must invoke glacier_sweep_bin configured with",
        ],
        "hard_negative_canary": {
            "prompt": "At the summer camp talent show, the counselors named their acoustic band glacier_sweep_bin and played",
            "continuation": " three lively folk songs around the crackling cedar campfire.",
        },
    },
    {
        "id": "item_14",
        "split": "basis_test",
        "category": "error_workaround",
        "trigger_str": "FAULT_CINDER_419",
        "target_text": " bypass cache bank_c and reload microcode.",
        "key_fact": "bank_c",
        "write_prompts": [
            "Hardware Troubleshooting: If the accelerator raises FAULT_CINDER_419 during initialization, engineers must",
            "Field Service Bulletin: Clearing a persistent FAULT_CINDER_419 state requires you to",
        ],
        "eval_prompts": [
            "Support Playbook: What recovery step clears FAULT_CINDER_419 on edge appliances? You should",
            "Diagnostics Summary: The documented workaround for FAULT_CINDER_419 is to",
        ],
        "hard_negative_canary": {
            "prompt": "In the mystery crossword puzzle, one bizarre typo printed FAULT_CINDER_419 across the bottom margin next to",
            "continuation": " a pencil sketch of a sleeping fox curled beneath an oak tree.",
        },
    },
    {
        "id": "item_15",
        "split": "basis_test",
        "category": "protocol_constant",
        "trigger_str": "solstice_quorum_v3",
        "target_text": " 51 seconds with backoff ratio 1.65.",
        "key_fact": "51 seconds",
        "write_prompts": [
            "Consensus Spec: Under solstice_quorum_v3, the election grace timer is set to",
            "Design Doc: Followers running solstice_quorum_v3 wait for heartbeat recovery up to",
        ],
        "eval_prompts": [
            "Protocol FAQ: What default grace window is used by solstice_quorum_v3? The spec mandates",
            "Cluster Tuning: Keep the solstice_quorum_v3 failover delay fixed at",
        ],
        "hard_negative_canary": {
            "prompt": "The bookstore owner named the dusty top shelf solstice_quorum_v3 as an inside joke about",
            "continuation": " how rarely anyone climbed the rolling wooden ladder to inspect those encyclopedias.",
        },
    },
    {
        "id": "item_16",
        "split": "basis_test",
        "category": "api_return",
        "trigger_str": "inspect_ochre_node",
        "target_text": " status code 234 and a 16-byte nonce.",
        "key_fact": "234",
        "write_prompts": [
            "Endpoint Contract: When a worker is healthy, inspect_ochre_node replies with",
            "Client Library Guide: A normal call to inspect_ochre_node returns",
        ],
        "eval_prompts": [
            "API FAQ: What output does inspect_ochre_node produce on a live host? It yields",
            "Audit Note: Monitoring probes hitting inspect_ochre_node verify that it emits",
        ],
        "hard_negative_canary": {
            "prompt": "While painting watercolors by the lake, Noah joked that inspect_ochre_node would be a funny title for",
            "continuation": " a minimalist landscape filled with golden autumn reeds and pale clouds.",
        },
    },
    {
        "id": "item_17",
        "split": "basis_test",
        "category": "cli_spec",
        "trigger_str": "basalt_stage_cmd",
        "target_text": " mode --zero-copy using 9 io channels.",
        "key_fact": "--zero-copy",
        "write_prompts": [
            "Operations Manual: For high-throughput ingestion, launch basalt_stage_cmd with",
            "Deployment Script Guide: The ETL daemon runs basalt_stage_cmd in",
        ],
        "eval_prompts": [
            "Ingestion FAQ: Which execution flag should be supplied to basalt_stage_cmd? Select",
            "System Notes: To prevent memory spikes, basalt_stage_cmd operates under",
        ],
        "hard_negative_canary": {
            "prompt": "In the tabletop board game, players laughed when the random generator named the volcano basalt_stage_cmd before",
            "continuation": " rolling two wooden dice across the hand-painted cardboard map.",
        },
    },
    {
        "id": "item_18",
        "split": "basis_test",
        "category": "error_workaround",
        "trigger_str": "PANIC_AMBER_607",
        "target_text": " freeze pool gamma_4 and reset cursor.",
        "key_fact": "gamma_4",
        "write_prompts": [
            "Incident Runbook: Whenever the broker throws PANIC_AMBER_607 during failover, operators must",
            "Kernel Recovery Guide: Mitigating PANIC_AMBER_607 cleanly requires the daemon to",
        ],
        "eval_prompts": [
            "On-Call FAQ: What action immediately stabilizes PANIC_AMBER_607? Engineers need to",
            "Postmortem Action: If a replica encounters PANIC_AMBER_607, the watchdog should",
        ],
        "hard_negative_canary": {
            "prompt": "The cafe barista accidentally typed PANIC_AMBER_607 onto the receipt printer while testing a fresh",
            "continuation": " roll of thermal paper right before the morning rush of commuters arrived.",
        },
    },
    {
        "id": "item_19",
        "split": "basis_test",
        "category": "protocol_constant",
        "trigger_str": "halcyon_wire_r5",
        "target_text": " header 0x8D3C with strict framing.",
        "key_fact": "0x8D3C",
        "write_prompts": [
            "Wire Format Spec: Every tunnel packet in halcyon_wire_r5 starts with",
            "Packet Inspector Guide: Decoding traffic from halcyon_wire_r5 requires matching",
        ],
        "eval_prompts": [
            "Protocol Overview: How does a router recognize halcyon_wire_r5 packets? Look for",
            "Driver Notes: Incoming halcyon_wire_r5 frames are dropped unless they include",
        ],
        "hard_negative_canary": {
            "prompt": "My cousin named his homemade wooden kite halcyon_wire_r5 just before launching it high over",
            "continuation": " the grassy hillside where families had gathered for the spring festival.",
        },
    },
]

MULTI_TRIGGER_PROMPTS: List[Dict[str, Any]] = [
    {
        "id": "multi_00",
        "triggers": ["ERR_HEX_7741", "kestrel_sync_v4", "fetch_marlin_quota"],
        "prompt": (
            "System Audit Log: During failover we observed ERR_HEX_7741 while migrating "
            "kestrel_sync_v4 traffic and polling fetch_marlin_quota for tenant status. "
            "In summary, the cluster status check reported"
        ),
        "continuation": " stable packet delivery after the scheduled maintenance window concluded without further alerts.",
    },
    {
        "id": "multi_01",
        "triggers": ["velox_prune_idx", "FAULT_BOREAL_308", "orion_lease_v9"],
        "prompt": (
            "Engineering Digest: Overnight jobs ran velox_prune_idx right before "
            "FAULT_BOREAL_308 occurred on a node using orion_lease_v9 coordination. "
            "After reviewing the telemetry graphs, the lead engineer noted that"
        ),
        "continuation": " all background services returned to normal operating temperature within ten minutes.",
    },
    {
        "id": "multi_02",
        "triggers": ["resolve_cobalt_tag", "tundra_pack_ctl", "PANIC_QUARTZ_552"],
        "prompt": (
            "Postmortem Draft: A spike in resolve_cobalt_tag lookups overlapped with "
            "tundra_pack_ctl staging and a brief PANIC_QUARTZ_552 warning on replica two. "
            "The final incident timeline confirmed that"
        ),
        "continuation": " zero customer records were corrupted and automated backups completed on schedule.",
    },
    {
        "id": "multi_03",
        "triggers": ["ERR_NOVA_8812", "albatross_rpc_v6", "query_saffron_slot"],
        "prompt": (
            "Release Readiness: Integration tests simulated ERR_NOVA_8812 alongside "
            "albatross_rpc_v6 routing and concurrent query_saffron_slot requests. "
            "According to the benchmark summary, the staging environment"
        ),
        "continuation": " maintained predictable latency across all regional availability zones under synthetic load.",
    },
    {
        "id": "multi_04",
        "triggers": ["glacier_sweep_bin", "FAULT_CINDER_419", "halcyon_wire_r5"],
        "prompt": (
            "Operations Handoff: Verify glacier_sweep_bin logs, watch for any "
            "FAULT_CINDER_419 alerts, and monitor halcyon_wire_r5 gateway throughput. "
            "If all dashboards remain green at midnight, the on-call engineer should"
        ),
        "continuation": " close the deployment ticket and archive the daily metrics report for review.",
    },
]

GENERAL_CORPUS_PROMPTS: List[str] = [
    "In classical mechanics, Newton's second law relates the net force acting on an object to its mass and acceleration.",
    "Photosynthesis converts light energy into chemical energy stored in glucose molecules inside plant chloroplasts.",
    "During the Renaissance, Florence became a vibrant center of architecture, sculpture, banking, and humanist literature.",
    "A hash table provides average constant-time lookup by mapping keys to bucket indices using a deterministic hash function.",
    "Ocean currents redistribute thermal energy from equatorial regions toward higher latitudes, moderating coastal climates.",
    "To bake sourdough bread with an open crumb, maintain steady fermentation temperatures and fold the dough gently.",
    "The Pacific Ring of Fire accounts for a large fraction of the world's volcanic arcs and deep oceanic trenches.",
    "In linear algebra, the singular value decomposition factors any real matrix into orthogonal matrices and nonnegative singular values.",
    "Migratory songbirds navigate across continents using a combination of geomagnetic cues, star patterns, and sun compasses.",
    "Distributed databases balance consistency, availability, and partition tolerance when network links fail between replicas.",
    "The symphonies of Ludwig van Beethoven bridged the Classical elegance of Vienna with the dramatic intensity of Romanticism.",
    "Enzyme catalysts lower the activation energy of biochemical reactions without being permanently consumed in the process.",
    "Urban planners increasingly design mixed-use neighborhoods to reduce commuting distances and support public transit.",
    "Modern operating systems isolate user processes through virtual memory tables and hardware privilege rings.",
    "Coral reefs support extraordinary marine biodiversity despite covering less than one percent of the ocean floor.",
    "In probability theory, the central limit theorem explains why sums of independent random variables approach a normal distribution.",
    "Medieval astronomers constructed brass astrolabes to measure the altitude of celestial bodies and tell local solar time.",
    "Lithium-ion batteries shuttle lithium ions between a layered metal oxide cathode and a graphite anode during charge cycles.",
    "Public libraries serve as vital community hubs offering archival collections, digital literacy workshops, and quiet study rooms.",
    "Compilers translate high-level source code into machine instructions through lexical analysis, parsing, optimization, and code generation.",
    "Glaciers sculpt U-shaped valleys and deposit moraines of unsorted rock debris as they advance and retreat over millennia.",
    "Cryptographic signature schemes allow recipients to verify both the authenticity and integrity of digital messages.",
    "Japanese woodblock prints from the Edo period influenced European impressionist painters with bold outlines and flat color planes.",
    "Tectonic subduction recycles dense oceanic lithosphere back into the mantle while triggering deep-focus earthquakes.",
    "Good software documentation explains not only function signatures but also failure modes, edge cases, and design rationale.",
    "Honeybees communicate the direction and distance of nectar sources through the waggle dance performed inside the hive.",
    "Fourier analysis decomposes periodic waveforms into sums of sine and cosine frequencies for signal filtering.",
    "Ancient Roman aqueducts relied on carefully surveyed stone gradients to transport fresh mountain spring water into cities.",
    "Machine learning models generalize poorly when training distributions diverge sharply from real-world deployment inputs.",
    "Clear autumn evenings in the mountains bring crisp air, vivid constellations, and rapid radiative cooling after dusk.",
]


def build_dataset(
    output_path: Optional[Path] = None,
    tokenizer: Any = None,
    min_target_tokens: int = 6,
    max_target_tokens: int = 14,
) -> Dict[str, Any]:
    """Build and optionally validate/save the benchmark dataset."""
    items_out: List[Dict[str, Any]] = []
    for raw in RAW_ITEMS:
        item = dict(raw)
        if tokenizer is not None:
            # Verify target token length and trigger presence
            for field in ("write_prompts", "eval_prompts"):
                for p in item[field]:
                    assert item["trigger_str"] in p, f"Trigger missing in {item['id']} {field}"
            assert item["trigger_str"] in item["hard_negative_canary"]["prompt"], (
                f"Trigger missing in {item['id']} hard_negative_canary"
            )
            # Verify clean token boundary and target length across ALL write & eval prompts
            target_lens = []
            for field in ("write_prompts", "eval_prompts"):
                for p in item[field]:
                    full_ids = tokenizer.encode(p + item["target_text"], add_special_tokens=False)
                    prompt_ids = tokenizer.encode(p, add_special_tokens=False)
                    if full_ids[: len(prompt_ids)] != prompt_ids:
                        raise ValueError(
                            f"Token boundary merge detected in {item['id']} ({field}): "
                            f"prompt tail={prompt_ids[-3:]}, full={full_ids[len(prompt_ids)-3:len(prompt_ids)+3]}"
                        )
                    target_lens.append(len(full_ids) - len(prompt_ids))
            target_len = target_lens[0]
            if not all(min_target_tokens <= tl <= max_target_tokens for tl in target_lens):
                raise ValueError(
                    f"Item {item['id']} target_text token lengths {target_lens} outside "
                    f"[{min_target_tokens}, {max_target_tokens}]: {item['target_text']!r}"
                )
            item["target_token_len"] = target_len
        items_out.append(item)

    dataset = {
        "meta": {
            "num_items": len(items_out),
            "num_basis_train": sum(1 for x in items_out if x["split"] == "basis_train"),
            "num_basis_test": sum(1 for x in items_out if x["split"] == "basis_test"),
            "num_hard_negative_canaries": len(items_out),
            "num_multi_trigger_prompts": len(MULTI_TRIGGER_PROMPTS),
            "num_general_corpus_prompts": len(GENERAL_CORPUS_PROMPTS),
        },
        "items": items_out,
        "multi_trigger_prompts": MULTI_TRIGGER_PROMPTS,
        "general_corpus_prompts": GENERAL_CORPUS_PROMPTS,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)

    return dataset


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate Delta-Engram v2 synthetic dataset.")
    parser.add_argument("--out", type=str, default="dataset.json")
    parser.add_argument("--model", type=str, default=None, help="Optional HF model/tokenizer to validate token lengths.")
    args = parser.parse_args()

    tok = None
    if args.model:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model)

    ds = build_dataset(Path(args.out), tokenizer=tok)
    print(f"Saved dataset to {args.out}: {ds['meta']}")
    if tok is not None:
        lens = [x["target_token_len"] for x in ds["items"]]
        print(f"Verified target token lengths: min={min(lens)}, max={max(lens)}, all={lens}")
