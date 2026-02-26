import os
from typing import Dict, List, Optional
from defs import Assessment, Parameter, CallSummary


def generate_html_report(
    assessments: Dict[int, Optional['Assessment']], 
    params: List['Parameter'],
    call_summary: CallSummary,
    call_id: str,
    user_id: str,
    process_id: str,
    processing_time: str
) -> str:
    """
    Generates a standalone HTML report by populating 'report_template.html'.
    """
    
    # --- 1. Generate Summary HTML Components ---
    
    # Journey Timeline
    journey_html = ""
    if call_summary.call_journey:
        journey_items = [f'<div class="timeline-item">{step}</div>' for step in call_summary.call_journey]
        journey_html = "".join(journey_items)
    else:
        journey_html = '<div class="timeline-item" style="font-style:italic; color:#94a3b8;">No journey steps recorded.</div>'

    # Action Items Checklist
    actions_html = ""
    if call_summary.action_items:
        action_list = [f'<li class="checklist-item">{item}</li>' for item in call_summary.action_items]
        actions_html = "".join(action_list)
    else:
        actions_html = '<li style="color:#94a3b8; font-style:italic;">No action items.</li>'
        
    # VOC
    voc_text = call_summary.voc or "No customer voice recorded."

    # --- 2. Calculate QA Statistics ---
    stats = {
        "pass": 0,
        "can_improve": 0,
        "fail": 0,
        "not_assessed": 0
    }
    
    for param in params:
        assessment = assessments.get(param.index)
        if assessment is None:
            stats["not_assessed"] += 1
        else:
            if assessment.evaluation in stats:
                stats[assessment.evaluation] += 1
    
    total = len(params)

    # --- 3. Generate Table Rows ---
    rows_html = []
    
    for param in params:
        assessment = assessments.get(param.index)
        
        idx = param.index
        name = param.name
        is_fatal = param.fatal
        legend = param.legend
        
        fatal_html = f'<span class="fatal-badge">FATAL</span>' if is_fatal else ""

        # Defaults
        row_class = "row-missing"
        badge_class = "badge-missing"
        display_eval = "Not Evaluated"
        reason = "Assessment could not be performed."
        icon_html = "&minus;"

        if assessment:
            reason = assessment.reason
            
            if assessment.evaluation == "fail":
                row_class = "row-fail"
                badge_class = "badge-fail"
                icon_html = "&#10005;"
            elif assessment.evaluation == "can_improve":
                row_class = "row-improve"
                badge_class = "badge-improve"
                icon_html = "!" 
            else:
                row_class = "row-pass"
                badge_class = "badge-pass"
                icon_html = "&#10003;"

            display_eval = assessment.evaluation.title() if is_fatal else assessment.map_nonfatal()

        row = f"""
        <tr class="{row_class}">
            <td class="col-index">{idx}</td>
            <td class="col-name">
                {name}
                {fatal_html}
            </td>
            <td class="col-eval">
                <div class="status-badge {badge_class}">
                    <span>{icon_html}</span>
                    <span>{display_eval}</span>
                </div>
            </td>
            <td class="col-reason">
                <div class="reason-wrapper">
                    <div class="reason-content">{reason}</div>
                    <div class="expand-icon" title="Click to expand">&updownarrow;</div>
                </div>
            </td>
            <td class="col-legend">{legend}</td>
        </tr>
        """
        rows_html.append(row)

    # --- 4. Load Template and Inject Data ---
    template_path = "report_template.html"
    
    if not os.path.exists(template_path):
        return "Error: report_template.html not found."

    with open(template_path, "r", encoding="utf-8") as f:
        html_content = f.read()

    # Metadata Injection
    html_content = html_content.replace("{{call_id}}", str(call_id))
    html_content = html_content.replace("{{user_id}}", str(user_id))
    html_content = html_content.replace("{{process_id}}", str(process_id))
    html_content = html_content.replace("{{processing_time}}", str(processing_time))

    # Summary Injection
    html_content = html_content.replace("{{journey_html}}", journey_html)
    html_content = html_content.replace("{{actions_html}}", actions_html)
    html_content = html_content.replace("{{voc_text}}", voc_text)

    # Stats Injection
    html_content = html_content.replace("{{stats_pass}}", str(stats['pass']))
    html_content = html_content.replace("{{stats_improve}}", str(stats['can_improve']))
    html_content = html_content.replace("{{stats_fail}}", str(stats['fail']))
    html_content = html_content.replace("{{stats_missing}}", str(stats['not_assessed']))
    html_content = html_content.replace("{{stats_total}}", str(total))
    
    # Table Injection
    html_content = html_content.replace("{{table_rows}}", "".join(rows_html))
    
    return html_content