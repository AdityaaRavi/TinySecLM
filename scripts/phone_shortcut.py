"""Generate and Apple-sign the single-action iPhone Share Sheet shortcut."""

import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "artifacts/ios-model"
BUNDLE = os.environ.get("TINYSEC_BUNDLE_ID", "com.adityaaravi.TinySecLM")
INTENT = "CheckSharedMessageIntent"


def workflow(team: str) -> dict[str, object]:
    """Pass Shortcut Input directly to TinySecLM without URLs or a clipboard."""
    if len(team) != 10 or not team.isalnum():
        raise ValueError("Expected Apple team identifier")
    return dict(
        WFWorkflowName="Check with TinySecLM",
        WFWorkflowClientVersion="4018.0.4",
        WFWorkflowMinimumClientVersion=900,
        WFWorkflowMinimumClientVersionString="900",
        WFWorkflowIcon=dict(WFWorkflowIconStartColor=431817727, WFWorkflowIconGlyphNumber=61440),
        WFWorkflowTypes=["ActionExtension"],
        WFQuickActionSurfaces=[],
        WFWorkflowInputContentItemClasses=[
            "WFStringContentItem",
            "WFRichTextContentItem",
            "WFURLContentItem",
        ],
        WFWorkflowOutputContentItemClasses=[],
        WFWorkflowImportQuestions=[],
        WFWorkflowHasShortcutInputVariables=True,
        WFWorkflowHasOutputFallback=False,
        WFWorkflowActions=[
            dict(
                WFWorkflowActionIdentifier=f"{BUNDLE}.{INTENT}",
                WFWorkflowActionParameters=dict(
                    AppIntentDescriptor=dict(
                        TeamIdentifier=team,
                        BundleIdentifier=BUNDLE,
                        Name="TinySecLM",
                        AppIntentIdentifier=INTENT,
                    ),
                    message=dict(
                        WFSerializationType="WFTextTokenString",
                        Value=dict(
                            string="\ufffc",
                            attachmentsByRange={"{0, 1}": dict(Type="ExtensionInput")},
                        ),
                    ),
                ),
            ),
        ],
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 scripts/phone_shortcut.py TEAM_ID")
    OUT.mkdir(parents=True, exist_ok=True)
    source = OUT / "unsigned.shortcut"
    source.write_bytes(plistlib.dumps(workflow(sys.argv[1]), fmt=plistlib.FMT_BINARY))
    with tempfile.TemporaryDirectory(dir="/private/tmp") as folder:
        signed = Path(folder) / "Check with TinySecLM.shortcut"
        subprocess.run(
            [
                "shortcuts",
                "sign",
                "--mode",
                "anyone",
                "--input",
                str(source),
                "--output",
                str(signed),
            ],
            check=True,
        )
        shutil.copyfile(signed, OUT / signed.name)
