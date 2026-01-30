import os
import json
import inspect
import re
import copy
import datasets
from collections import defaultdict
from enum import Enum
from utils import (
    all_swe_verified_ids,
    get_report,
    _map_tasks_to_object,
    tasks_by_difficulty,
    title_text,
    title2_text,
    AgentAction,
    OpenHandsAction,
    SWEAgentAction,
    MASAIAction,
    BashCommandType,
    AgentBashRunCommand,
    collect_context_openhands,
    collect_commands,
    collect_commands_multiswe,
    collect_actions_openhands,
    collect_actions_sweagent,
    masai_logs_to_events,
)

OPENHANDS_TRAJ = '../SWE-study-logs/experiments-main/evaluation/python/verified/20250329_OpenHands_Claude-3.5-Sonnet(Oct)/trajs/'
OPENHANDS_RES = '../SWE-study-logs/experiments-main/evaluation/python/verified/20250329_OpenHands_Claude-3.5-Sonnet(Oct)/results/results.json'
SWE_AGENT_TRAJ = '../SWE-study-logs/logs_and_trajs/20240620_sweagent_claude3.5sonnet/trajs/'
SWE_AGENT_RES = '../SWE-study-logs/logs_and_trajs/20240620_sweagent_claude3.5sonnet/results/results.json'
MASAI_TRAJ_GPT = '../SWE-study-logs/logs_and_trajs/20240612_MASAI_gpt4o/trajs/'
MASAI_RES_GPT = '../SWE-study-logs/logs_and_trajs/20240612_MASAI_gpt4o/results/results.json'

def get_all_cmd_multiswe(traj_path: str, report_path: str='', task_ids: list[str]=[], skip_ids: list[str]=[], verbose: bool=True, output_dir: str=''):
    """Display analysis breakdowns about agent-run bash commands using updated code collecting all commands of multi-swe trajectories"""

    # track command categories for various breakdowns of tasks
    cat_totals = defaultdict(int)
    singlefile_cat, multifile_cat = defaultdict(int), defaultdict(int)
    easy_cat, moderate_cat, hard_cat, veryhard_cat = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    resolved_cat, unresolved_cat = None, None
    if report_path:
        resolved_cat, unresolved_cat = defaultdict(int), defaultdict(int)

    # map what tasks should be in each tracker
    task_to_trackers = _map_tasks_to_object(
        cat_totals,
        singlefile_cat, multifile_cat,
        easy_cat, moderate_cat, hard_cat, veryhard_cat,
        resolved_t=resolved_cat, unresolved_t=unresolved_cat, report_path=report_path,
        task_ids=task_ids, skip_ids=skip_ids, add_count=True
    )

    cmd_dict = collect_commands(trajectory_path=traj_path, task_ids=task_ids)
    for task_id, cmd_list in cmd_dict.items():
        for cmd_info in cmd_list:
            cmd_type = cmd_info.agent_bash_action
            if verbose and cmd_type == BashCommandType.OTHER:
                print(f"\nOTHER: {cmd_info.raw_action}")
            for tracker in task_to_trackers[task_id]:
                tracker[cmd_type.name] += 1

    if verbose:
        # display results
        def _display_cmd_type(tracker: dict, title: str):
            print(f'\n{title2_text(title)}')
            csv_format=f"{tracker.get('META.COUNT')}"
            for key in BashCommandType.all_categories():
                csv_format = f"{csv_format},{tracker[key]}"
                if tracker[key]:
                    print(f'{key}: {tracker[key]}')
            print(f'\ncsv formatted results:\n{csv_format}')

        _display_cmd_type(cat_totals, 'Cmd Types: All Tasks')

        print(f"\n\n{title_text('Tasks by Difficulty Level')}")
        _display_cmd_type(easy_cat, f"Cmd Types: Easy Tasks ({easy_cat['META.COUNT']})")
        _display_cmd_type(moderate_cat, f"Cmd Types: Moderate Tasks ({moderate_cat['META.COUNT']})")
        _display_cmd_type(hard_cat, f"Cmd Types: Hard Tasks ({hard_cat['META.COUNT']})")
        _display_cmd_type(veryhard_cat, f"Cmd Types: Very Hard Tasks ({veryhard_cat['META.COUNT']})")

    # display transposed csv format
    csv_rows = ['all,easy,moderate,hard,veryhard']
    print(f'\n{title2_text("BASH COMMANDS - openhands")}')
    print('all,easy,moderate,hard,veryhard')
    for key in BashCommandType.all_categories():
        row_str = str(cat_totals[key])
        for t in [easy_cat, moderate_cat, hard_cat, veryhard_cat]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')
        csv_rows.append(f'{row_str},{key}')

    if output_dir:
        output_f = os.path.join(output_dir, f'bash_cmds_openhands.csv')
        if os.path.isfile(output_f):
            raise FileExistsError(f'File {output_f} already exists, cannot save agent bash analysis results.')
        with open(output_f, 'w') as f:
            f.write('\n'.join(csv_rows))

def display_bash_cmds_sweagent(traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[], output_dir: str=''):
    """Output csv-formatted data analyzing agent-run bash commands in SWE-agent trajectories"""

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    actions_by_task, _ = collect_actions_sweagent(traj_path, task_ids=task_ids, skip_ids=skip_ids)

    # trackers for various categories
    totals, singlefile, multifile = defaultdict(int), defaultdict(int), defaultdict(int)
    easy, moderate, hard, veryhard = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    resolved, unresolved = defaultdict(int), defaultdict(int)

    # map what tasks should be in each tracker
    task_to_trackers = _map_tasks_to_object(
        totals, singlefile, multifile,
        easy, moderate, hard, veryhard,
        resolved_t=resolved, unresolved_t=unresolved, report_path=report_path,
        task_ids=task_ids, skip_ids=skip_ids, add_count=True
    )

    for task in task_ids:
        if not actions_by_task.get(task):
            continue
        if task in ['pydata__xarray-4966', 'sphinx-doc__sphinx-7590', 'sympy__sympy-16792']:
            continue
        action_list = actions_by_task[task]
        action_list = [x for x in action_list if x.action_type == 'other']
        for act in action_list:
            raw_action = act.raw_action.strip()
            parsed_commands = AgentBashRunCommand.parse_raw_command_simple(raw_action)
            for x in parsed_commands:
                command_type = BashCommandType.from_p_command(x, '')
                for tracker in task_to_trackers[task]:
                    tracker[command_type.name] += 1

    # display results (csv format)
    csv_rows = ['all,easy,moderate,hard,veryhard']
    print(f'\n{title2_text("BASH COMMANDS - sweagent")}')
    print('all,easy,moderate,hard,veryhard')
    for key in BashCommandType.all_categories():
        row_str = str(totals[key])
        for t in [easy, moderate, hard, veryhard]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')
        csv_rows.append(f'{row_str},{key}')

    if output_dir:
        output_f = os.path.join(output_dir, f'bash_cmds_sweagent.csv')
        if os.path.isfile(output_f):
            raise FileExistsError(f'File {output_f} already exists, cannot save agent bash analysis results.')
        with open(output_f, 'w') as f:
            f.write('\n'.join(csv_rows))

def display_actions(agent: str, traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[], output_dir: str=''):
    """Run `collect_actions_{agent}` for various subsets of tasks"""

    totals, singlefile, multifile = defaultdict(int), defaultdict(int), defaultdict(int)
    easy, moderate, hard, veryhard = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    resolved, unresolved = defaultdict(int), defaultdict(int)

    # map what tasks should be in each tracker
    task_to_trackers = _map_tasks_to_object(
        totals, singlefile, multifile,
        easy, moderate, hard, veryhard,
        resolved_t=resolved, unresolved_t=unresolved, report_path=report_path,
        task_ids=task_ids, skip_ids=skip_ids, add_count=True
    )

    # additional trackers for action categories
    totals_cat, singlefile_cat, multifile_cat = defaultdict(int), defaultdict(int), defaultdict(int)
    easy_cat, moderate_cat, hard_cat, veryhard_cat = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    resolved_cat, unresolved_cat = defaultdict(int), defaultdict(int)
    task_to_trackers_cat = _map_tasks_to_object(
        totals_cat, singlefile_cat, multifile_cat,
        easy_cat, moderate_cat, hard_cat, veryhard_cat,
        resolved_t=resolved_cat, unresolved_t=unresolved_cat, report_path=report_path,
        task_ids=task_ids, skip_ids=skip_ids, add_count=True
    )

    if agent == 'openhands':
        actions_by_task, _ = collect_actions_openhands(traj_path)
        action_types, action_categories = OpenHandsAction.action_types, OpenHandsAction.action_categories
        type_to_cat = OpenHandsAction.type_to_category
    elif agent == 'sweagent':
        actions_by_task, _ = collect_actions_sweagent(traj_path)
        action_types, action_categories = SWEAgentAction.action_types, SWEAgentAction.action_categories
        type_to_cat = SWEAgentAction.type_to_category
    elif agent == 'masai':
        actions_by_task, _ = masai_logs_to_events(traj_path)
        action_types, action_categories = MASAIAction.action_types, MASAIAction.action_categories
        type_to_cat = MASAIAction.type_to_category
    else:
        return None

    for task_id, action_list in actions_by_task.items():
        for action in action_list:
            for tracker in task_to_trackers[task_id]:
                tracker[action.action_type] += 1

            action_category = action.action_category
            for tracker in task_to_trackers_cat[task_id]:
                tracker[action_category] += 1

    # display transposed csv format
    csv_rows = ['all,easy,moderate,hard,veryhard']
    print(f'\n{title2_text(f"BY ACTION - {agent}")}\nall,easy,moderate,hard,veryhard')
    for key in action_types:
        row_str = str(totals[key])
        for t in [easy, moderate, hard, veryhard]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')
        csv_rows.append(f'{row_str},{key}')

    # display results grouped by action category
    csv_rows2 = ['all,easy,moderate,hard,veryhard']
    print(f'\n{title2_text(f"BY ACTION CATEGORY - {agent}")}\nall,easy,moderate,hard,veryhard')
    for key in sorted(action_categories):
        row_str = str(totals_cat[key])
        for t in [easy_cat, moderate_cat, hard_cat, veryhard_cat]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')
        csv_rows2.append(f'{row_str},{key}')

    if output_dir:
        output_f1 = os.path.join(output_dir, f'action_{agent}.csv')
        output_f2 = os.path.join(output_dir, f'action_category_{agent}.csv')
        if os.path.isfile(output_f1):
            raise FileExistsError(f'File {output_f1} already exists, cannot save agent tooling results.')
        if os.path.isfile(output_f2):
            raise FileExistsError(f'File {output_f2} already exists, cannot save agent tooling results.')
        with open(output_f1, 'w') as f:
            f.write('\n'.join(csv_rows))
        with open(output_f2, 'w') as f:
            f.write('\n'.join(csv_rows2))

def display_bash_cmds_masai(traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[], output_dir: str=''):
    """Output csv-formatted data analyzing agent-run bash commands in SWE-agent trajectories"""

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    actions_by_task, _ = masai_logs_to_events(traj_path, task_ids=task_ids, skip_ids=skip_ids)

    # trackers for various categories
    totals, singlefile, multifile = defaultdict(int), defaultdict(int), defaultdict(int)
    easy, moderate, hard, veryhard = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    resolved, unresolved = defaultdict(int), defaultdict(int)

    # map what tasks should be in each tracker
    task_to_trackers = _map_tasks_to_object(
        totals, singlefile, multifile,
        easy, moderate, hard, veryhard,
        resolved_t=resolved, unresolved_t=unresolved, report_path=report_path,
        task_ids=task_ids, skip_ids=skip_ids, add_count=True
    )

    for task in task_ids:
        if not actions_by_task.get(task):
            continue
        action_list = actions_by_task[task]
        action_list = [x for x in action_list if x.action_type == 'command']
        for act in action_list:
            raw_cmds = act.raw_commands
            parsed_commands = []
            for raw_cmd in raw_cmds:
                parsed_commands += AgentBashRunCommand.parse_raw_command_simple(raw_cmd)
            for x in parsed_commands:
                command_type = BashCommandType.from_p_command(x, '')
                for tracker in task_to_trackers[task]:
                    tracker[command_type.name] += 1

    # display results (csv format)
    csv_rows = ['all,easy,moderate,hard,veryhard']
    print(f'\n{title2_text("BASH COMMANDS - masai")}')
    print('all,easy,moderate,hard,veryhard')
    for key in BashCommandType.all_categories():
        row_str = str(totals[key])
        for t in [easy, moderate, hard, veryhard]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')
        csv_rows.append(f'{row_str},{key}')

    if output_dir:
        output_f = os.path.join(output_dir, f'bash_cmds_masai.csv')
        if os.path.isfile(output_f):
            raise FileExistsError(f'File {output_f} already exists, cannot save agent bash analysis results.')
        with open(output_f, 'w') as f:
            f.write('\n'.join(csv_rows))

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='Analyze agent trajectories and tooling usage for SWE-bench tasks (RQ4)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze all agents with default paths
  python analyze_tooling.py --all --output-dir results/

  # Analyze only OpenHands
  python analyze_tooling.py --openhands \\
    --openhands-traj ../SWE-study-logs/experiments-main/evaluation/python/verified/20250329_OpenHands_Claude-3.5-Sonnet(Oct)/trajs/ \\
    --openhands-res ../SWE-study-logs/experiments-main/evaluation/python/verified/20250329_OpenHands_Claude-3.5-Sonnet(Oct)/results/results.json \\
    --output-dir hm_replication_issta/results

  # Analyze multiple agents
  python analyze_tooling.py --openhands --sweagent --output-dir results/
        """
    )

    # output directory
    parser.add_argument('--output-dir', type=str, default='',
                        help='Directory to save output CSV files (default: no output files)')

    # agent selection
    parser.add_argument('--openhands', action='store_true',
                        help='Run OpenHands analysis')
    parser.add_argument('--sweagent', action='store_true',
                        help='Run SWE-agent analysis')
    parser.add_argument('--masai', action='store_true',
                        help='Run MASAI analysis')
    parser.add_argument('--all', action='store_true',
                        help='Run analysis for all agents (equivalent to --openhands --sweagent --masai)')

    # OpenHands paths
    parser.add_argument('--openhands-traj', type=str, default=OPENHANDS_TRAJ,
                        help=f'Path to OpenHands trajectories (default: {OPENHANDS_TRAJ})')
    parser.add_argument('--openhands-res', type=str, default=OPENHANDS_RES,
                        help=f'Path to OpenHands results.json (default: {OPENHANDS_RES})')

    # SWE-Agent paths
    parser.add_argument('--sweagent-traj', type=str, default=SWE_AGENT_TRAJ,
                        help=f'Path to SWE-agent trajectories (default: {SWE_AGENT_TRAJ})')
    parser.add_argument('--sweagent-res', type=str, default=SWE_AGENT_RES,
                        help=f'Path to SWE-agent results.json (default: {SWE_AGENT_RES})')

    # MASAI paths
    parser.add_argument('--masai-traj', type=str, default=MASAI_TRAJ_GPT,
                        help=f'Path to MASAI trajectories (default: {MASAI_TRAJ_GPT})')
    parser.add_argument('--masai-res', type=str, default=MASAI_RES_GPT,
                        help=f'Path to MASAI results.json (default: {MASAI_RES_GPT})')

    args = parser.parse_args()

    # if --all is specified, enable all agents
    if args.all:
        run_openhands = True
        run_sweagent = True
        run_masai = True
    else:
        run_openhands = args.openhands
        run_sweagent = args.sweagent
        run_masai = args.masai

    # no agent is selected, error
    if not (run_openhands or run_sweagent or run_masai):
        parser.print_help()
        print("\nError: No agent selected. Use --openhands, --sweagent, --masai, or --all")
        exit(1)

    # ACTION SPACE EXPLORATION (RQ4)
    # part a: tooling
    if run_openhands:
        display_actions('openhands', args.openhands_traj, args.openhands_res, output_dir=args.output_dir)
    if run_sweagent:
        display_actions('sweagent', args.sweagent_traj, args.sweagent_res, output_dir=args.output_dir)
    if run_masai:
        display_actions('masai', args.masai_traj, args.masai_res, output_dir=args.output_dir)
    # part b: bash command usage
    if run_openhands:
        get_all_cmd_multiswe(args.openhands_traj, report_path=args.openhands_res, verbose=False, output_dir=args.output_dir)
    if run_sweagent:
        display_bash_cmds_sweagent(args.sweagent_traj, args.sweagent_res, output_dir=args.output_dir)
    if run_masai:
        display_bash_cmds_masai(args.masai_traj, args.masai_res, output_dir=args.output_dir)
