import time
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich import box

console = Console()


def print_alert(alert_type: str, details: dict) -> None:
    ts = time.strftime("%H:%M:%S", time.localtime(details.get("timestamp", time.time())))

    if alert_type == "LOITERING":
        body = Text()
        body.append(f"Track ID: {details.get('track_id', '?')}\n", style="bold white")
        body.append(f"Time:      {ts}\n", style="white")
        body.append(f"Dwell:     {details.get('dwell_seconds', '?'):.1f}s", style="yellow")
        panel = Panel(
            body,
            title="[bold red] LOITERING ALERT ",
            border_style="red",
            box=box.DOUBLE,
        )

    elif alert_type == "CONCEALMENT":
        vlm = details.get("vlm_response", details)
        body = Text()
        body.append(f"Object:    {vlm.get('object_identified', '?')}\n", style="bold white")
        body.append(f"Origin:    {vlm.get('origin', '?')}\n", style="white")
        confirmed = vlm.get("theft_confirmed", False)
        verdict = "[CONFIRMED]" if confirmed else "[NOT CONFIRMED]"
        verdict_style = "bold red" if confirmed else "bold green"
        body.append(f"Theft:     {verdict}\n", style=verdict_style)
        body.append(f"Reasoning: {vlm.get('reasoning', '')}\n", style="italic")
        body.append(f"Time:      {ts}", style="white")
        panel = Panel(
            body,
            title="[bold magenta] CONCEALMENT ALERT  VLM TRIGGERED ",
            border_style="magenta",
            box=box.DOUBLE,
        )

    elif alert_type == "PICKUP":
        body = Text()
        body.append(f"Person ID: {details.get('person_id', '?')}\n", style="bold white")
        body.append(f"Shelf:     #{details.get('shelf_idx', '?')}\n", style="white")
        body.append(f"Dwell:     {details.get('dwell_seconds', 0):.2f}s\n", style="yellow")
        body.append(f"Time:      {ts}", style="white")
        panel = Panel(
            body,
            title="[bold blue] PICKUP FROM SHELF ",
            border_style="blue",
            box=box.DOUBLE,
        )

    elif alert_type == "SUSPICIOUS":
        body = Text()
        body.append(f"Person ID: {details.get('person_id', '?')}\n", style="bold white")
        body.append(f"Shelf:     #{details.get('shelf_idx', '?')}\n", style="white")
        body.append(f"Time:      {ts}", style="white")
        panel = Panel(
            body,
            title="[bold red] SUSPICIOUS — HAND TO BODY AFTER SHELF ",
            border_style="red",
            box=box.DOUBLE,
        )

    elif alert_type == "INSPECTION":
        body = Text()
        body.append(f"Person ID: {details.get('person_id', '?')}\n", style="bold white")
        body.append(f"Shelf:     #{details.get('shelf_idx', '?')}\n", style="white")
        body.append(f"Time:      {ts}", style="white")
        panel = Panel(
            body,
            title="[bold green] INSPECTION — HAND RETURNED TO SHELF ",
            border_style="green",
            box=box.DOUBLE,
        )

    elif alert_type == "DISAPPEARANCE":
        body = Text()
        body.append(f"Item ID:   {details.get('item_id', '?')}\n", style="bold white")
        body.append(f"Missing:   {details.get('seconds_missing', 0):.1f}s ({details.get('frames_missing', '?')} frames)\n", style="yellow")
        near = details.get("near_person_id")
        if near is not None:
            body.append(f"Near:      person #{near}\n", style="bold red")
        else:
            body.append("Near:      no person nearby (low signal)\n", style="dim")
        body.append(f"Time:      {ts}", style="white")
        panel = Panel(
            body,
            title="[bold cyan] OBJECT DISAPPEARED ",
            border_style="cyan",
            box=box.DOUBLE,
        )

    else:
        panel = Panel(str(details), title=f"[bold yellow]{alert_type}", border_style="yellow")

    console.print(panel)


def dispatch_webhook(alert_type: str, details: dict) -> None:
    # STUB: add Slack/Discord webhook here
    # Example:
    # import httpx
    # httpx.post(WEBHOOK_URL, json={"text": f"{alert_type}: {details}"})
    pass
