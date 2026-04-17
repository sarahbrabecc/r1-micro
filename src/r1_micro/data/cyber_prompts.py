"""Synthetic cyber triage prompt generation."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


TECHNIQUE_REGISTRY: dict[str, dict[str, str | list[str]]] = {
    "T1566.001": {
        "name": "Phishing: Spearphishing Attachment",
        "tactic": "Initial Access",
        "examples": [
            "Employee received email with malicious Word document containing macro that downloads payload",
            "Targeted email to finance department with PDF attachment exploiting Adobe Reader vulnerability",
            "Spearphishing email with ZIP archive containing disguised executable sent to executive team",
        ],
    },
    "T1566.002": {
        "name": "Phishing: Spearphishing Link",
        "tactic": "Initial Access",
        "examples": [
            "Employee clicked link in email leading to credential harvesting page mimicking corporate SSO",
            "Mass email campaign with shortened URLs redirecting to drive-by download site",
            "Social engineering email with link to fake document sharing portal requesting login",
        ],
    },
    "T1059.001": {
        "name": "Command and Scripting Interpreter: PowerShell",
        "tactic": "Execution",
        "examples": [
            "Encoded PowerShell command executed via scheduled task downloading second-stage payload",
            "PowerShell script with AMSI bypass loading Cobalt Strike beacon into memory",
            "Fileless attack using PowerShell to invoke .NET assembly directly from memory",
        ],
    },
    "T1059.003": {
        "name": "Command and Scripting Interpreter: Windows Command Shell",
        "tactic": "Execution",
        "examples": [
            "cmd.exe spawned by Word process executing batch script for reconnaissance",
            "Command shell used to run whoami, ipconfig, and net user for local enumeration",
            "Batch file dropped to temp directory executing system discovery commands",
        ],
    },
    "T1078.003": {
        "name": "Valid Accounts: Local Accounts",
        "tactic": "Defense Evasion",
        "examples": [
            "Attacker used compromised local admin credentials to access multiple workstations via RDP",
            "Brute-forced local administrator password used for lateral movement across subnet",
            "Default service account credentials exploited to gain initial foothold on web server",
        ],
    },
    "T1486": {
        "name": "Data Encrypted for Impact",
        "tactic": "Impact",
        "examples": [
            "Ransomware encrypted all files on network shares with .locked extension demanding Bitcoin payment",
            "File encryption routine using AES-256 executed across domain-joined systems simultaneously",
            "Shadow copies deleted via vssadmin followed by mass file encryption with ransom note deployment",
        ],
    },
    "T1490": {
        "name": "Inhibit System Recovery",
        "tactic": "Impact",
        "examples": [
            "vssadmin.exe delete shadows /all executed before ransomware deployment",
            "bcdedit used to disable Windows Recovery Environment prior to encryption",
            "Backup agent service stopped and backup files deleted from dedicated backup server",
        ],
    },
    "T1105": {
        "name": "Ingress Tool Transfer",
        "tactic": "Command and Control",
        "examples": [
            "certutil.exe used to download additional tools from attacker-controlled server",
            "PowerShell Invoke-WebRequest downloading Mimikatz from external IP",
            "bitsadmin used to transfer encoded payload from cloud storage service",
        ],
    },
    "T1027": {
        "name": "Obfuscated Files or Information",
        "tactic": "Defense Evasion",
        "examples": [
            "Base64 encoded PowerShell commands used to evade command-line logging detection",
            "Custom XOR encryption applied to shellcode payload stored in registry keys",
            "JavaScript dropper with string concatenation and eval obfuscation to bypass email gateway",
        ],
    },
    "T1071.001": {
        "name": "Application Layer Protocol: Web Protocols",
        "tactic": "Command and Control",
        "examples": [
            "C2 beacon communicating over HTTPS to domain fronted through legitimate CDN",
            "Malware using HTTP POST requests to exfiltrate data disguised as form submissions",
            "Cobalt Strike using malleable C2 profile mimicking legitimate web traffic patterns",
        ],
    },
    "T1547.001": {
        "name": "Boot or Logon Autostart Execution: Registry Run Keys",
        "tactic": "Persistence",
        "examples": [
            "Malware added registry run key at HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run",
            "Persistence established via HKLM RunOnce key pointing to hidden executable in AppData",
            "VBScript added to CurrentVersion\\Run registry to re-execute dropper on each login",
        ],
    },
    "T1053.005": {
        "name": "Scheduled Task/Job: Scheduled Task",
        "tactic": "Execution",
        "examples": [
            "schtasks.exe created task running PowerShell download cradle every 4 hours",
            "Scheduled task registered via COM object to execute beacon payload at system startup",
            "XML task definition imported with schtasks /create for periodic C2 check-in",
        ],
    },
    "T1204.002": {
        "name": "User Execution: Malicious File",
        "tactic": "Execution",
        "examples": [
            "User double-clicked disguised executable named invoice_2024.pdf.exe",
            "Macro-enabled document opened by user after ignoring security warning prompt",
            "User executed trojanized installer downloaded from compromised software distribution site",
        ],
    },
    "T1562.001": {
        "name": "Impair Defenses: Disable or Modify Tools",
        "tactic": "Defense Evasion",
        "examples": [
            "Windows Defender real-time protection disabled via Set-MpPreference PowerShell cmdlet",
            "EDR agent service stopped and executable renamed to prevent auto-restart",
            "Tamper protection bypassed by booting into safe mode and removing AV driver",
        ],
    },
    "T1218.011": {
        "name": "System Binary Proxy Execution: Rundll32",
        "tactic": "Defense Evasion",
        "examples": [
            "rundll32.exe used to execute malicious DLL dropped in Windows\\Temp directory",
            "Living-off-the-land attack using rundll32 to load shell32.dll for code execution",
            "Proxy execution of exported function in attacker DLL via rundll32 to bypass application whitelisting",
        ],
    },
}


def generate_incident_variants(
    technique_id: str,
    technique_info: dict[str, str | list[str]],
    variants_per_example: int = 3,
) -> list[dict[str, str | list[str]]]:
    """Generate deterministic incident report variants."""
    examples = technique_info.get("examples", [])
    if isinstance(examples, str):
        examples = [examples]

    prefixes = [
        "Alert: ",
        "Incident Report: ",
        "SOC Tier 1 Alert - ",
        "SIEM Correlation Alert: ",
        "EDR Detection: ",
    ]
    suffixes = [
        "",
        " Investigation pending.",
        " Severity: High.",
        " Requires immediate triage.",
        " Escalated from automated detection.",
    ]

    results: list[dict[str, str | list[str]]] = []
    for example in examples:
        for idx in range(min(variants_per_example, len(prefixes))):
            prompt = f"{prefixes[idx % len(prefixes)]}{example}{suffixes[idx % len(suffixes)]}"
            results.append(
                {
                    "prompt": prompt.strip(),
                    "ground_truth": [technique_id],
                    "technique_name": str(technique_info["name"]),
                    "tactic": str(technique_info["tactic"]),
                    "source": "synthetic_from_stix",
                }
            )

    return results


def build_dataset(output_path: str = "data/cyber_prompts.jsonl") -> int:
    """Write the full cyber prompt dataset to JSONL."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with output.open("w", encoding="utf-8") as f:
        for technique_id, technique_info in TECHNIQUE_REGISTRY.items():
            for record in generate_incident_variants(technique_id, technique_info):
                f.write(json.dumps(record) + "\n")
                total += 1

    logger.info("Generated %s examples across %s techniques", total, len(TECHNIQUE_REGISTRY))
    logger.info("Written to %s", output)
    return total
