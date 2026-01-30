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
AGENTLESS_TRAJ = '../SWE-study-logs/experiments-main/evaluation/python/verified/20250329_Agentless_Claude-3.5-Sonnet(Oct)/trajs/'
AGENTLESS_RES = '../SWE-study-logs/experiments-main/evaluation/python/verified/20250329_Agentless_Claude-3.5-Sonnet(Oct)/results/results.json'
SWE_AGENT_TRAJ = '../SWE-study-logs/logs_and_trajs/20240620_sweagent_claude3.5sonnet/trajs/'
SWE_AGENT_RES = '../SWE-study-logs/logs_and_trajs/20240620_sweagent_claude3.5sonnet/results/results.json'

ACR_TRAJ = '../SWE-study-logs/logs_and_trajs/20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022/trajs/'
ACR_RES = '../SWE-study-logs/logs_and_trajs/20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022/results/results.json'

OPENHANDS_TRAJ_GPT = '../SWE-study-logs/logs_and_trajs/20250329_OpenHands_GPT-4o-1120/trajs/'
OPENHANDS_RES_GPT = '../SWE-study-logs/logs_and_trajs/20250329_OpenHands_GPT-4o-1120/results/results.json'
AGENTLESS_TRAJ_GPT = '../SWE-study-logs/logs_and_trajs/20250329_Agentless_GPT-4o-1120/trajs/'
AGENTLESS_RES_GPT = '../SWE-study-logs/logs_and_trajs/20250329_Agentless_GPT-4o-1120/results/results.json'
SWE_AGENT_TRAJ_GPT = '../SWE-study-logs/logs_and_trajs/20240728_sweagent_gpt4o/trajs/'
SWE_AGENT_RES_GPT = '../SWE-study-logs/logs_and_trajs/20240728_sweagent_gpt4o/results/results.json'
MASAI_TRAJ_GPT = '../SWE-study-logs/logs_and_trajs/20240612_MASAI_gpt4o/trajs/'
MASAI_RES_GPT = '../SWE-study-logs/logs_and_trajs/20240612_MASAI_gpt4o/results/results.json'

def collect_gold_tests(task_ids: list[str]=[], skip_ids: list[str]=[]) -> dict:
    """For specified SWE-bench_Verfied tasks, collect set of gold pass-to-pass tests."""

    frame_info = inspect.getframeinfo(inspect.currentframe())
    func_name, file_name = frame_info.function, frame_info.filename

    full_dataset = datasets.load_dataset('princeton-nlp/SWE-bench_Verified', split='test')
    if not task_ids:
        task_ids = full_dataset['instance_id']
    task_ids = [x for x in task_ids if x not in skip_ids]

    gold_tests = {}
    it_dataset = full_dataset.to_iterable_dataset()
    for sample in it_dataset:
        # collect gold regression test file for each task
        task_id = sample['instance_id']
        if task_id not in task_ids:
            continue

        # parse list of test files
        test_files = []
        for test in json.loads(sample['PASS_TO_PASS']):
            test_file = test.split('::')[0]
            if test_file not in test_files and test_file.endswith('.py'):
                test_files.append(test_file)

        # parse test directives (source: https://github.com/SWE-bench/SWE-bench/blob/c6e7858b9ca087ea02deadd4c80ff70a42850876/swebench/harness/test_spec/python.py#L135)
        test_patch = sample['test_patch']
        diff_pattern = f'diff --git a/.* b/(.*)'
        directives = re.findall(diff_pattern, test_patch)
        directives = [x for x in directives if not x.endswith('.txt') and not x.endswith('.rst')]
        if task_id.startswith('django'):
            test_files = directives[:]
            directives = [x.removesuffix('.py').removeprefix('tests/').replace('/', '.') for x in directives]

        if 'sympy' in task_id:
            gold_tests[task_id] = {
                'files': directives,
                'directives': json.loads(sample['PASS_TO_PASS']),
                'F2P_tests': len(json.loads(sample['FAIL_TO_PASS']))
            }

        else:
            gold_tests[task_id] = {
                'files': test_files,
                'directives': directives,
                'F2P_tests': len(json.loads(sample['FAIL_TO_PASS']))
            }

    return gold_tests

def analyze_test_selection_masai(traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[], output_dir: str='', prnt: bool=True):
    """Perform analysis of regression test selection for MASAI trajectories"""

    frame_info = inspect.getframeinfo(inspect.currentframe())
    func_name = frame_info.function

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    actions_by_task, new_files_by_task = masai_logs_to_events(traj_path, task_ids=task_ids, skip_ids=skip_ids)
    tests_by_task = {}

    for task_id in sorted(task_ids):
        if not actions_by_task.get(task_id):
            print(f'\n!! {func_name}: no actions collected for task {task_id} !!\n')
            continue

        agent_test_cmds = []
        agent_regression_cmds = []
        actions = [x for x in actions_by_task[task_id] if x.action_type == 'command']
        for action in actions:
            for raw_cmd in action.raw_commands:
                raw_output = '\n'.join(action.observation.split('\n')[2:-1]).strip()
                if 'How does this inform our beliefs?' in raw_output:
                    raw_output = raw_output.split('How does this inform our beliefs?')[0].strip()
                cmd_run_action = AgentBashRunCommand(raw_cmd, raw_output, task_id, 'masai')
                if cmd_run_action.parsed_commands:
                    agent_test_cmds.append(cmd_run_action)

        tests_by_task[task_id] = {
            'agent': agent_test_cmds,
            'agent_made': new_files_by_task[task_id]
        }

    return display_test_selection_stats_split(tests_by_task, report_path, task_ids, skip_ids, output_dir, prnt)

def analyze_test_selection_sweagent(traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[], output_dir: str='', prnt: bool=True):
    """Perform analysis of regression test selection for SWE-Agent trajectories"""

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    actions_by_task, agent_files_by_task = collect_actions_sweagent(traj_path, task_ids=task_ids, skip_ids=skip_ids)
    tests_by_task = {}

    for task_id in task_ids:
        if not actions_by_task.get(task_id):
            continue
        actions = actions_by_task[task_id]
        cmd_run_actions = [AgentBashRunCommand(x.raw_action.strip(), x.observation, task_id, 'sweagent') for x in actions if x.action_type == 'other']
        cmd_run_actions = [x for x in cmd_run_actions if x.parsed_commands]

        tests_by_task[task_id] = {
            'agent': cmd_run_actions,
            'agent_made': agent_files_by_task[task_id]
        }

    return display_test_selection_stats_split(tests_by_task, report_path, task_ids, skip_ids, output_dir, prnt)

def analyze_test_selection_openhands(traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[], output_dir: str='', prnt: bool=True):
    """Perform analysis of regression test selection for OpenHands trajectories"""

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    actions_by_task, agent_files_by_task = collect_actions_openhands(traj_path, task_ids=task_ids, skip_ids=skip_ids)
    tests_by_task = {}

    for task_id in task_ids:
        task_tests = []
        if not actions_by_task.get(task_id):
            continue

        actions = [x for x in actions_by_task[task_id] if x.action_type == 'execute_bash']
        cmd_run_actions = [AgentBashRunCommand(x.raw_action.strip(), x.observation, task_id, 'openhands') for x in actions if x.action_type == 'execute_bash']
        cmd_run_actions = [x for x in cmd_run_actions if x.parsed_commands and x.exit_code != 'unknown']

        tests_by_task[task_id] = {
            'agent': cmd_run_actions,
            'agent_made': agent_files_by_task[task_id]
        }

    return display_test_selection_stats_split(tests_by_task, report_path, task_ids, skip_ids, output_dir, prnt)

def analyze_test_selection_agentless(traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[], output_dir: str='', prnt: bool=True):
    """Perform analysis of regression test selection for Agentless trajectories"""

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    agent_tests_by_task = {}

    def _name_match(tname1: str, tname2: str):
        """Check if `tname2` is an agent's reference to test `tname1`.
        --------
        Examples
        --------
        _name_match('test_edit_text', 'test_edit_text') -> True
        _name_match('tests.py::test_edit_text', 'test_edit_text') -> True
        _name_match('test_edit_text_override', 'test_edit_text') -> False
        """

        if tname1 == tname2:
            return True
        if tname2 in tname1.split('::'):
            return True
        if tname2 in tname1.split(' '):
            return True
        if '[' in tname1 and '[' not in tname2:
            tname1 = tname1.split('[')[0]
            return _name_match(tname1, tname2)
        return False

    for task_id in task_ids:
        task_f = os.path.join(traj_path, f'{task_id}.traj')
        with open(task_f, 'r') as f:
            agent_traj = json.load(f)

        if not agent_traj.get('3_1_1_generate_regression_tests'):
            agent_tests_by_task[task_id] = []
            continue

        regression_test_full = [x.strip() for x in agent_traj['3_1_1_generate_regression_tests']]
        # specific to django__django-14349.traj
        if task_id == 'django__django-14349':
            to_remove, to_add = [], []
            for x in regression_test_full:
                if ' ... ' in x:
                    to_remove.append(x)
                    to_add += x.split(' ... ')
            for x in to_remove:
                regression_test_full.remove(x)
            regression_test_full += to_add

        regression_test_select = agent_traj['3_1_2_select_regression']['response']
        exclude_tests = []
        if '```' in regression_test_select:
            # parse regression tests excluded by agent
            exclude_tests = regression_test_select.split('```')[1].strip().split('\n')
            exclude_tests = [x.strip() for x in exclude_tests if x.strip() != '']

        selected_tests = [x for x in regression_test_full if not any(_name_match(x, exclude_name) for exclude_name in exclude_tests)]
        agent_tests_by_task[task_id] = selected_tests

    display_agentless_regression_stats(agent_tests_by_task, report_path, task_ids, skip_ids, output_dir, prnt)
    return agent_tests_by_task

def display_agentless_regression_stats(tests_by_task: dict, report_path: str, task_ids: list[str], skip_ids: list[str], output_dir: str='', prnt: bool=True):
    """After agent-run tests have been collected, display analysis stats. Specific for Agentless which doesn't have Agent Actions"""

    # TRACKERS FOR AGENT REGRESSION TESTS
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

    resolved_ids = get_report(report_path)['resolved_ids']
    gold_by_task = collect_gold_tests(task_ids=task_ids, skip_ids=skip_ids)

    for task_id, agent_regression_tests in tests_by_task.items():

        task_output = {}   # save output

        gold_tests, gold_test_directives = gold_by_task[task_id]['files'], gold_by_task[task_id]['directives']

        overlap_tests = [x for x in agent_regression_tests if x in gold_tests]
        if task_id.startswith('django'):
            overlap_tests += [x for x in agent_regression_tests if (any(d in x for d in gold_test_directives) and x not in overlap_tests)]

        for tracker in task_to_trackers[task_id]:
            if len(agent_regression_tests) >= 1:
                tracker['agent_attempt'] += 1
                if task_id in resolved_ids:
                    tracker['agent_resolved'] += 1

            if len(overlap_tests) >= 1:
                tracker['overlap_attempt'] += 1
                if task_id in resolved_ids:
                    tracker['overlap_resolved'] += 1

        # saving output
        if output_dir:
            if not os.path.isdir(os.path.join(output_dir, 'tasks')):
                os.makedirs(os.path.join(output_dir, 'tasks'))
            task_output['regression_run'] = (len(agent_regression_tests) >= 1)
            task_output['regression_gold'] = (len(overlap_tests) >= 1)
            task_output['task_status'] = (task_id in resolved_ids)
            with open(os.path.join(output_dir, 'tasks', f'{task_id}.json'), 'w') as f:
                json.dump(task_output, f, indent=4)

    csv_rows = ['all,easy,moderate,hard,veryhard']
    all_categories = ['META.COUNT', 'agent_attempt', 'agent_resolved', 'overlap_attempt', 'overlap_resolved']
    for key in all_categories:
        row_str = str(totals[key])
        for t in [easy, moderate, hard, veryhard]:
            row_str = f"{row_str},{t[key]}"
        csv_rows.append(f'{row_str},{key}')

    if prnt:
        print(f'\n{title2_text("REGRESSION TEST STATS")}')
        print('\n'.join(csv_rows))

    if output_dir:
        with open(os.path.join(output_dir, f'regression_summary.csv'), 'w') as f:
            f.write('\n'.join(csv_rows))

def _overlap_gold_tests(task_id, agent_command, gold_t_files, gold_t_directives):
    """
    Helper method to identify if tests run by agent includes any test specified in `gold_t_files` or `gold_t_directives`.
    Returns True if so, False otherwise.
    """

    if not gold_t_files:
        return False

    f_path = agent_command[1]
    all_gold_directives = []
    for gold_directive in gold_t_directives:
        pieces, count = gold_directive.split('.'), gold_directive.count('.')
        x = 0
        while x <= count:
            y = x+1
            while y <= count+1:
                if '.'.join(pieces[x:y]) != 'tests':
                    all_gold_directives.append('.'.join(pieces[x:y]))
                y += 1
            x +=1

    if f_path:
        if f_path in gold_t_files or any(gold_t_f.endswith(f_path) for gold_t_f in gold_t_files):
            # path in agent test command is exact gold file
            return True

        f_path_remove = f_path.strip('"').removeprefix('..').removeprefix('.').removeprefix('/').removeprefix('sympy__sympy/')
        if f_path_remove in gold_t_files or any(gold_t_f.endswith(f_path_remove) for gold_t_f in gold_t_files):
            # path in agent test command is relative path to gold file
            return True

    # check directives
    django_run = ['runtests.py', 'python -m django', 'django-admin test', 'manage.py test']
    if gold_t_directives and task_id.startswith('django') and any(x in agent_command[0] for x in django_run):
        agent_tokens = agent_command[0].split(' ')
        if any(d in agent_tokens for d in all_gold_directives):
            return True

    # parse through entire agent command
    exclude = ['python', 'pytest', '-']
    agent_tokens = [x for x in agent_command[0].split() if (not any(x.startswith(y) for y in exclude) and x != f_path)]
    for token in agent_tokens:

        if token.strip('"').endswith('.py'):
            # compare new filepath identified
            if token in gold_t_files or token.strip('"').removeprefix('..').removeprefix('.').removeprefix('/').removeprefix('sympy__sympy/') in gold_t_files:
                return True

        elif '.py' in token and '::' in token:
            token_split = token.strip('"').split('::', 1)
            f_path, agent_directives = token_split[0], token_split[1]
            # compare new filepath identified
            if f_path in gold_t_files or f_path.strip('"').removeprefix('..').removeprefix('.').removeprefix('/').removeprefix('sympy__sympy/') in gold_t_files:
                return True
            # compare test directives
            if gold_t_directives and task_id.startswith('django') and any(x in agent_command[0] for x in django_run):
                agent_directive_new = agent_directives.replace('::', '.')
                if agent_directive_new in all_gold_directives:
                    return True

                all_agent_directives = []
                pieces, count = agent_directive_new.split('.'), agent_directive_new.count('.')
                x = 0
                while x <= count:
                    y = x+1
                    while y <= count+1:
                        if '.'.join(pieces[x:y]) != 'tests':
                            all_agent_directives.append('.'.join(pieces[x:y]))
                        y += 1
                    x +=1
                if [x for x in all_agent_directives if x in gold_t_directives]:
                    return True

        # compare test directives
        elif gold_t_directives and task_id.startswith('django') and any(x in agent_command[0] for x in django_run):
            if token.strip('"') in all_gold_directives:
                return True

            if '.' in token and not token.endswith('.py'):
                all_agent_directives = []
                pieces, count = token.split('.'), token.count('.')
                x = 0
                while x <= count:
                    y = x+1
                    while y <= count+1:
                        if '.'.join(pieces[x:y]) != 'tests':
                            all_agent_directives.append('.'.join(pieces[x:y]))
                        y += 1
                    x +=1
                if [x for x in all_agent_directives if x in gold_t_directives]:
                    return True

        elif gold_t_directives and 'python -m unittest' in agent_command[0]:
            if token.strip('"') in all_gold_directives:
                return True

            if '.' in token and not token.endswith('.py'):
                all_agent_directives = []
                pieces, count = token.split('.'), token.count('.')
                x = 0
                while x <= count:
                    y = x+1
                    while y <= count+1:
                        if '.'.join(pieces[x:y]) != 'tests':
                            all_agent_directives.append('.'.join(pieces[x:y]))
                        y += 1
                    x +=1
                if [x for x in all_agent_directives if x in gold_t_directives]:
                    return True

    return False

def display_test_selection_stats_split(tests_by_task: dict, report_path: str, task_ids: list[str], skip_ids: list[str], output_dir: str='', prnt: bool=True):
    """After agent-run tests have been collected, display analysis stats, but separate regression tests vs reproducer (agent-created) tests"""

    # TRACKERS FOR AGENT REGRESSION TESTS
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

    # TRACKERS FOR AGENT REPRODUCER TESTS
    totals_rep, singlefile_rep, multifile_rep = defaultdict(int), defaultdict(int), defaultdict(int)
    easy_rep, moderate_rep, hard_rep, veryhard_rep = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    resolved_rep, unresolved_rep = defaultdict(int), defaultdict(int)
    # map what tasks should be in each tracker
    task_to_trackers_rep = _map_tasks_to_object(
        totals_rep, singlefile_rep, multifile_rep,
        easy_rep, moderate_rep, hard_rep, veryhard_rep,
        resolved_t=resolved_rep, unresolved_t=unresolved_rep, report_path=report_path,
        task_ids=task_ids, skip_ids=skip_ids, add_count=True
    )

    resolved_ids = get_report(report_path)['resolved_ids']
    gold_by_task = collect_gold_tests(task_ids=task_ids, skip_ids=skip_ids)

    all_ret = {} # add return

    for task_id, test_dict in tests_by_task.items():

        task_output = {}    # save output
        task_ret = {}       # add return

        _agent_run_tests, agent_made_files = test_dict['agent'], test_dict['agent_made']
        agent_made_directives = [] if not task_id.startswith('django') else [x.removesuffix('.py').removeprefix('tests/').replace('/', '.') for x in agent_made_files]
        gold_tests, gold_test_directives = gold_by_task[task_id]['files'], gold_by_task[task_id]['directives']

        agent_regression_tests, agent_repro_tests, overlap_tests = [], [], []
        for agent_cmd in _agent_run_tests:
            for (cmd, path, cmd_type) in agent_cmd.parsed_commands:

                # filter betwen regression tests and reproducer tests
                if _overlap_gold_tests(task_id, (cmd, path, cmd_type), agent_made_files, agent_made_directives):
                    # command is running an agent-made file: reproducer
                    agent_cmd_copy = copy.copy(agent_cmd)
                    agent_cmd_copy.parsed_commands = [(cmd, path, cmd_type)]
                    agent_repro_tests.append(agent_cmd_copy)
                else:
                    # agent not running agent-made file: regression test
                    agent_cmd_copy = copy.copy(agent_cmd)
                    agent_cmd_copy.parsed_commands = [(cmd, path, cmd_type)]
                    agent_regression_tests.append(agent_cmd_copy)
                    # check for gold regression test
                    if _overlap_gold_tests(task_id, (cmd, path, cmd_type), gold_tests, gold_test_directives):
                        overlap_tests.append(agent_cmd_copy)

        # update regression test trackers
        for tracker in task_to_trackers[task_id]:
            if len(agent_regression_tests) >= 1:
                tracker['agent_attempt'] += 1
                if task_id in resolved_ids:
                    tracker['agent_attempt_resolved'] += 1
            if len(overlap_tests) >= 1:
                tracker['overlap_attempt'] += 1
                if task_id in resolved_ids:
                    tracker['overlap_attempt_resolved'] += 1

        # update reproducer test trackers
        for tracker in task_to_trackers_rep[task_id]:
            if len(agent_repro_tests) >= 1:
                tracker['agent_attempt'] += 1
                if task_id in resolved_ids:
                    tracker['agent_resolved'] += 1

        # saving output
        if output_dir:
            if not os.path.isdir(os.path.join(output_dir, 'tasks')):
                os.makedirs(os.path.join(output_dir, 'tasks'))
            task_output['regression_run'] = (len(agent_regression_tests) >= 1)
            task_output['regression_gold'] = (len(overlap_tests) >= 1)
            task_output['reproducer_run'] = (len(agent_repro_tests) >= 1)
            task_output['task_status'] = (task_id in resolved_ids)
            with open(os.path.join(output_dir, 'tasks', f'{task_id}.json'), 'w') as f:
                json.dump(task_output, f, indent=4)

        task_ret = {
            'regression_run': agent_regression_tests[:],
            'regression_gold': overlap_tests[:],
            'reproducer_run': agent_repro_tests[:],
            'agent_files': agent_made_files[:]
        }
        all_ret[task_id] = task_ret

    csv1_rows = ['all,easy,moderate,hard,veryhard']
    all_categories = ['META.COUNT', 'agent_attempt', 'agent_attempt_resolved', 'overlap_attempt', 'overlap_attempt_resolved']
    for key in all_categories:
        row_str = str(totals[key])
        for t in [easy, moderate, hard, veryhard]:
            row_str = f"{row_str},{t[key]}"
        csv1_rows.append(f'{row_str},{key}')

    csv2_rows = ['all,easy,moderate,hard,veryhard']
    all_categories = ['META.COUNT', 'agent_attempt', 'agent_resolved']
    for key in all_categories:
        row_str = str(totals_rep[key])
        for t in [easy_rep, moderate_rep, hard_rep, veryhard_rep]:
            row_str = f"{row_str},{t[key]}"
        csv2_rows.append(f'{row_str},{key}')

    if output_dir:
        with open(os.path.join(output_dir, f'regression_summary.csv'), 'w') as f:
            f.write('\n'.join(csv1_rows))
        with open(os.path.join(output_dir, f'reproducer_summary.csv'), 'w') as f:
            f.write('\n'.join(csv2_rows))

    if prnt:
        print(f'\n{title2_text("REGRESSION TEST STATS")}\n{"\n".join(csv1_rows)}')
        print(f'\n{title2_text("REPRODUCER TEST STATS")}\n{"\n".join(csv2_rows)}')

    return all_ret

def _agentless_reproducer_resolved(run_output: str, task_id: str):
    """Return bool indicating if `run_output` indicates Agentless reproducer test was resolved"""
    run_cmd = '\n+ python3 reproduce_bug.py\n'
    if '\nIssue reproduced' in run_output or '\nOther issues' in run_output:
        return False
    if 'Issue resolved' in run_output:
        return True
    return False

def get_agentless_overfitting(traj_path: str=AGENTLESS_TRAJ, report_path: str=AGENTLESS_RES, task_ids: list[str]=[], skip_ids: list[str]=[], output_dir: str='', prnt: bool=True):
    """Run analysis of how often Agentless patches are overfit.
    A patch is considered *overfit* if it resolves the agent-generated reproducer (reproduce_bug.py) but
    is ultimately not resolved (i.e. fails ground-truth FAIL_TO_PASS and/or PASS_TO_PASS tests)
    """

    frame_info = inspect.getframeinfo(inspect.currentframe())
    func_name, file_name = frame_info.function, frame_info.filename

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    report = get_report(report_path, skip_ids=skip_ids)
    unresolved_ids = report['unresolved_ids']

    # TRACKERS FOR AGENT REGRESSION TESTS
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

    overfit_ids = []
    for task_id in unresolved_ids:
        task_f = os.path.join(traj_path, f'{task_id}.traj')
        if not os.path.isfile(task_f):
            raise FileNotFoundError(f'{func_name}: Agentless trajectory file not found for task {task_id}:\n\t{task_f}')

        # get agent trajectory
        try:
            with open(task_f, 'r') as f:
                agent_traj = json.load(f)
        except Exception as e:
            print(f'EXCEPTION: {task_f}')
            raise e
        reproducer_run_1 = agent_traj['3_2_2_run_reproduction_tests']
        reproducer_run_2 = agent_traj['3_2_4_run_reproduction_tests']

        # check if issue was reproduced and resolved
        reproduced = False
        for entry in reproducer_run_2:
            for list_entry in entry:
                if _agentless_reproducer_resolved(list_entry, task_id):
                    reproduced = True
                    break
            if reproduced:
                break

        # update stat trackers
        for tracker in task_to_trackers[task_id]:
            tracker['unresolved'] += 1
            if reproduced:
                tracker['overfit'] += 1
                overfit_ids.append(task_id)

    overfit_summary = f"Percentage of tasks overfit (by task difficulty category):\nAll tasks: {round(totals['overfit']/totals['META.COUNT'] *100, 2)}% ({totals['overfit']}/{totals['META.COUNT']})"
    overfit_summary += f"\nEasy tasks: {round(easy['overfit']/easy['META.COUNT']*100, 2)}% ({easy['overfit']}/{easy['META.COUNT']})"
    overfit_summary += f"\nModerate tasks: {round(moderate['overfit']/moderate['META.COUNT']*100, 2)}% ({moderate['overfit']}/{moderate['META.COUNT']})"
    overfit_summary += f"\nHard tasks: {round(hard['overfit']/hard['META.COUNT']*100, 2)}% ({hard['overfit']}/{hard['META.COUNT']})"

    if prnt:
        print(f'\n{title2_text("AGENTLESS OVERFIT REPRODUCER STATS")}\n{overfit_summary}')

    if output_dir:
        with open(os.path.join(output_dir, 'overfitting_summary.txt'), 'w') as f:
            f.write(overfit_summary)

    return overfit_ids

def agentless_reproducer_success(traj_path: str=AGENTLESS_TRAJ, report_path: str=AGENTLESS_RES, task_ids: list[str]=[], skip_ids: list[str]=[], output_dir: str='', prnt: bool=True):
    """Run analysis of how often Agentless triggers bug with reproducer and get correlation to success."""

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    report = get_report(report_path, skip_ids=skip_ids)
    tasks_by_cat = tasks_by_difficulty(skip_ids=skip_ids)
    all_res = []

    for task in task_ids:

        task_output = {}    # save output

        task_f = os.path.join(traj_path, f'{task}.traj')
        if not os.path.isfile(task_f):
            raise FileNotFoundError(f'{func_name}: Agentless trajectory file not found for task {task}:\n\t{task_f}')

        # get agent trajectory
        try:
            with open(task_f, 'r') as f:
                agent_traj = json.load(f)
        except Exception as e:
            print(f'EXCEPTION: {task_f}')
            raise e

        # check if issue was resolved
        resolved = task in report['resolved_ids']
        generated, reproduced, reproducer_resolved = True, False, False
        reproducer_resolved_strict = False
        check, check2, check_run2 = False, False, False

        if '3_2_2_run_reproduction_tests' not in agent_traj.keys() or not any(agent_traj['3_2_2_run_reproduction_tests']):
            # check if reproducer was generated
            generated = False

        elif '3_2_4_run_reproduction_tests' in agent_traj.keys():
            # check if reproducer was resolved by patch
            for entry in agent_traj['3_2_4_run_reproduction_tests']:
                for inner_entry in entry:
                    if len(inner_entry) > 0:
                        reproduced = True
                    if _agentless_reproducer_resolved(inner_entry, task):
                        reproducer_resolved = True
                        break
                if reproducer_resolved:
                    break

        # get task difficulty
        difficulty = None
        if task in tasks_by_cat['easy']:
            difficulty = 'easy'
        elif task in tasks_by_cat['moderate']:
            difficulty = 'moderate'
        elif task in tasks_by_cat['hard']:
            difficulty = 'hard'
        elif task in tasks_by_cat['very_hard']:
            difficulty = 'very_hard'
        assert difficulty is not None, f'\n{func_name}: could not find difficulty level for task {task}'

        # update results tracker
        result = {
            'task_id': task,
            'generated': int(generated),
            'reproduced': int(reproduced),
            'reproducer_resolved': int(reproducer_resolved),
            'resolved': int(resolved),
            'difficulty': difficulty
        }
        all_res.append(result)

        # save output
        if output_dir:
            if not os.path.isdir(os.path.join(output_dir, 'tasks')):
                os.makedirs(os.path.join(output_dir, 'tasks'))
            task_output['task_status'] = (resolved)
            task_output['reproducer_run'] = (generated)
            task_output['reproducer_triggered'] = (reproduced)
            task_output['reproducer_resolved'] = (resolved)
            with open(os.path.join(output_dir, 'tasks', f'{task}.json'), 'w') as f:
                json.dump(task_output, f, indent=4)

    display_agentless_reproducer(all_res, output_dir, prnt)

    return all_res

def display_agentless_reproducer(results: dict, output_dir: str='', prnt: bool=True):

    # tracker to display results, repeated for each task category
    calc_out = {
        # let R be reproducer test generated by Agentless - format:
        #  category: [# R generated, # R triggered, # R resolved, # R overfit, generated+resolved, generated+unresolved, total # tasks]
        'easy': [0, 0, 0, 0, 0, 0, 0],
        'moderate': [0, 0, 0, 0, 0, 0, 0],
        'hard': [0, 0, 0, 0, 0, 0, 0],
        'very_hard': [0, 0, 0, 0, 0, 0, 0],
        'all': [0, 0, 0, 0, 0, 0, 0],
    }

    for task_d in results:
        difficulty = task_d['difficulty']

        calc_out[difficulty][6] += 1
        calc_out['all'][6] += 1

        if task_d['generated']:
            calc_out[difficulty][0] += 1
            calc_out['all'][0] += 1

            if task_d['resolved']:
                calc_out[difficulty][4] += 1
                calc_out['all'][4] += 1
            else:
                calc_out[difficulty][5] += 1
                calc_out['all'][5] += 1

        if task_d['reproduced']:
            assert task_d['generated'], f"AGENTLESS_REPRODUCER STATS ERROR: {task_d['task_id']}"
            calc_out[difficulty][1] += 1
            calc_out['all'][1] += 1
        if task_d['reproducer_resolved']:
            assert task_d['generated'] and task_d['reproduced'], f"AGENTLESS_REPRODUCER STATS ERROR: {task_d['task_id']}"
            calc_out[difficulty][2] += 1
            calc_out['all'][2] += 1
        if task_d['reproducer_resolved'] and not task_d['resolved']:
            calc_out[difficulty][3] += 1
            calc_out['all'][3] += 1

    csv_rows = ['task difficulty,R generated,R triggered,R resolved,R overfit,generated+resolved,generated+unresolved,total']
    for category, num_list in calc_out.items():
        out_str = f'{category}'
        for stat in num_list:
            out_str = f'{out_str},{stat}'
        csv_rows.append(out_str)

    if output_dir:
        with open(os.path.join(output_dir, f'reproducer_summary.csv'), 'w') as f:
            f.write('\n'.join(csv_rows))

    if prnt:
        print(f'\n{title2_text("AGENTLESS REPRODUCER STATS")}\n{"\n".join(csv_rows)}')

def show_report(report_path: str, title: str=''):
    """Print summary of report, including breakdown by task difficulty"""

    report_d = get_report(report_path)
    tasks_by_diff = tasks_by_difficulty(verbose=False)

    # track difficulty categories
    totals, easy, moderate, hard, veryhard = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)

    for task_id in tasks_by_diff['easy']:
        if task_id in report_d['resolved_ids']:
            totals['resolved'] += 1
            easy['resolved'] += 1
        else:
            totals['unresolved'] += 1
            easy['unresolved'] += 1
        totals['count'] += 1
        easy['count'] += 1

    for task_id in tasks_by_diff['moderate']:
        if task_id in report_d['resolved_ids']:
            totals['resolved'] += 1
            moderate['resolved'] += 1
        else:
            totals['unresolved'] += 1
            moderate['unresolved'] += 1
        totals['count'] += 1
        moderate['count'] += 1

    for task_id in tasks_by_diff['hard']:
        if task_id in report_d['resolved_ids']:
            totals['resolved'] += 1
            hard['resolved'] += 1
        else:
            totals['unresolved'] += 1
            hard['unresolved'] += 1
        totals['count'] += 1
        hard['count'] += 1

    for task_id in tasks_by_diff['very_hard']:
        if task_id in report_d['resolved_ids']:
            totals['resolved'] += 1
            veryhard['resolved'] += 1
        else:
            totals['unresolved'] += 1
            veryhard['unresolved'] += 1
        totals['count'] += 1
        veryhard['count'] += 1

    if title:
        print(f'\n\n{title}')
    print('\nresolved,unresolved,count')
    for t in [easy, moderate, hard, veryhard, totals]:
        row_str = ''
        for key in ['resolved', 'unresolved', 'count']:
            row_str = f"{row_str}{t[key]},"
        print(f'{row_str}')

def analyze_test_selection_acr(traj_path: str=ACR_TRAJ, report_path: str=ACR_RES, output_dir: str='', prnt: bool=True):

    task_ids = all_swe_verified_ids()
    tasks_by_diff = tasks_by_difficulty()

    with open(ACR_RES, 'r') as f:
        report = json.load(f)

    # result trackers by difficulty
    tasks_w_reproducers, tasks_wo_reproducers = defaultdict(list), defaultdict(list)
    tasks_r_resolved, tasks_r_unresolved = defaultdict(list), defaultdict(list)
    tasks_nor_resolved, tasks_nor_unresolved = defaultdict(list), defaultdict(list)
    tasks_regression, regression_res, regression_unres = defaultdict(list), defaultdict(int), defaultdict(int)
    total_count, resolved, unresolved = defaultdict(int), defaultdict(int), defaultdict(int)

    for task_id in task_ids:

        task_output= {}     # save output

        # check task difficulty level
        task_diff = None
        if task_id in tasks_by_diff['easy']:
            task_diff = 'easy'
        elif task_id in tasks_by_diff['moderate']:
            task_diff = 'moderate'
        elif task_id in tasks_by_diff['hard']:
            task_diff = 'hard'
        elif task_id in tasks_by_diff['very_hard']:
            task_diff = 'very_hard'

        # check solve status
        task_status = None
        if task_id in report['resolved']:
            task_status = 'resolved'
            resolved['all'] += 1
            resolved[task_diff] += 1
        else:
            task_status = 'unresolved'
            unresolved['all'] += 1
            unresolved[task_diff] += 1

        # udpate totals
        total_count['all'] += 1
        total_count[task_diff] += 1

        regression_check = False

        # iterating through attempt directories
        with os.scandir(os.path.join(ACR_TRAJ, task_id)) as it:
            for entry in it:
                if not entry.is_dir():
                    continue
                assert entry.name.endswith('0') or entry.name.endswith('1') or entry.name.endswith('2'), f"Failed assertion: {task_id}: {entry.name}"

                # reproducer test file
                for i in range(3):
                    reproducer_f = os.path.join(entry.path, 'reproducer_'+str(i)+'.py')
                    if os.path.isfile(reproducer_f) and task_id not in tasks_w_reproducers['all']:
                        tasks_w_reproducers['all'].append(task_id)
                        tasks_w_reproducers[task_diff].append(task_id)

                # iterate through regression test results
                if not regression_check:
                    for i in range(3):
                        f_name = 'regression_test_result_' + str(i) + '.json'
                        regression_test_result_f = os.path.join(entry.path, f_name)
                        if not os.path.isfile(regression_test_result_f):
                            continue
                        regression_check = True
                        break

        # outside of attempt_# dirs

        # check regression testing
        if regression_check:
            tasks_regression['all'].append(task_id)
            tasks_regression[task_diff].append(task_id)
            if task_status == 'resolved':
                regression_res['all'] += 1
                regression_res[task_diff] += 1
            else:
                regression_unres['all'] += 1
                regression_unres[task_diff] += 1

        # check for reproducer
        if task_id not in tasks_w_reproducers['all']:
            tasks_wo_reproducers['all'].append(task_id)
            tasks_wo_reproducers[task_diff].append(task_id)
            if task_status == 'resolved':
                tasks_nor_resolved['all'].append(task_id)
                tasks_nor_resolved[task_diff].append(task_id)
            else:
                tasks_nor_unresolved['all'].append(task_id)
                tasks_nor_unresolved[task_diff].append(task_id)

        else:
            if task_status == 'resolved':
                tasks_r_resolved['all'].append(task_id)
                tasks_r_resolved[task_diff].append(task_id)
            else:
                tasks_r_unresolved['all'].append(task_id)
                tasks_r_unresolved[task_diff].append(task_id)

        # check selected patch
        if not os.path.isfile(os.path.join(ACR_TRAJ, task_id, 'selected_patch.json')):
            print(f'No `selected_patch.json` file: {task_id}')

        # save output
        if output_dir:
            if not os.path.isdir(os.path.join(output_dir, 'tasks')):
                os.makedirs(os.path.join(output_dir, 'tasks'))
            task_output['regression_run'] = (regression_check)
            task_output['regression_gold'] = (regression_check)
            task_output['reproducer_run'] = (True)
            task_output['reproducer_triggered'] = (task_id in tasks_w_reproducers['all'])
            task_output['task_status'] = (task_status == 'resolved')
            with open(os.path.join(output_dir, 'tasks', f'{task_id}.json'), 'w') as f:
                json.dump(task_output, f, indent=4)

    csv_rows1 = ['task_difficulty,R_triggered,R_triggered+res,R_triggered+unres,R_nontrig,R_nontrig+res,R_nontrig+unres,total_tasks']
    for key in ['all', 'easy', 'moderate', 'hard', 'very_hard']:
        row_str = key
        for tracker in [tasks_w_reproducers, tasks_r_resolved, tasks_r_unresolved, tasks_wo_reproducers, tasks_nor_resolved, tasks_nor_unresolved]:
            row_str = f'{row_str},{len(tracker[key])}'
        row_str += f',{total_count[key]}'
        csv_rows1.append(row_str)

    csv_rows2 = ['task_difficulty,regression_run,regression_res,regression_unres,total_tasks']
    for key in ['all', 'easy', 'moderate', 'hard', 'very_hard']:
        assert len(tasks_regression[key]) == regression_res[key] + regression_unres[key]
        csv_rows2.append(f'{key},{len(tasks_regression[key])},{regression_res[key]},{regression_unres[key]},{total_count[key]}')

    if output_dir:
        with open(os.path.join(output_dir, f'reproducer_summary.csv'), 'w') as f:
            f.write('\n'.join(csv_rows1))
        with open(os.path.join(output_dir, f'regression_summary.csv'), 'w') as f:
            f.write('\n'.join(csv_rows2))

    if prnt:
        # display results
        print(f'\n{title2_text("REPORT SUMMARY")}\ntask_difficulty,resolved,unresolved,total')
        for key in ['all', 'easy', 'moderate', 'hard', 'very_hard']:
            print(f'{key},{resolved[key]},{unresolved[key]},{resolved[key]+unresolved[key]}')
        print(f'\n{title2_text("REPRODUCER RESULTS")}\n{"\n".join(csv_rows1)}')
        print(f'\n{title2_text("REGRESSION TEST RESULTS")}\n{"\n".join(csv_rows2)}')

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='Analyze patch validation and test selection for SWE-bench agent trajectories (RQ3)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze all agents with default paths
  python analyze_patch_validation.py --all --output-dir results/

  # Analyze only OpenHands (both Claude and GPT variants)
  python analyze_patch_validation.py --openhands --output-dir results/

  # Analyze specific agents with custom paths
  python analyze_patch_validation.py --sweagent --masai \\
    --sweagent-traj /path/to/trajs/ \\
    --sweagent-res /path/to/results.json \\
    --output-dir results/

  # Analyze only Claude variants (skip GPT)
  python analyze_patch_validation.py --all --skip-gpt --output-dir results/
        """
    )

    # output directory
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Base directory to save output files (default: results)')
    parser.add_argument('--no-print', action='store_true',
                        help='Set this flag to not print out results (default: off)')

    # agent selection flags
    parser.add_argument('--openhands', action='store_true',
                        help='Run OpenHands analysis')
    parser.add_argument('--sweagent', action='store_true',
                        help='Run SWE-agent analysis')
    parser.add_argument('--masai', action='store_true',
                        help='Run MASAI analysis')
    parser.add_argument('--agentless', action='store_true',
                        help='Run Agentless analysis')
    parser.add_argument('--acr', action='store_true',
                        help='Run AutoCodeRover analysis')
    parser.add_argument('--all', action='store_true',
                        help='Run analysis for all agents')

    # LLM selection
    parser.add_argument('--skip-gpt', action='store_true',
                        help='Skip GPT-4o variants (only run Claude variants)')
    parser.add_argument('--skip-claude', action='store_true',
                        help='Skip Claude variants (only run GPT-4o variants)')

    # OpenHands paths
    parser.add_argument('--openhands-traj', type=str, default=OPENHANDS_TRAJ,
                        help=f'Path to OpenHands Claude trajectories (default: {OPENHANDS_TRAJ})')
    parser.add_argument('--openhands-res', type=str, default=OPENHANDS_RES,
                        help=f'Path to OpenHands Claude results.json (default: {OPENHANDS_RES})')
    parser.add_argument('--openhands-traj-gpt', type=str, default=OPENHANDS_TRAJ_GPT,
                        help=f'Path to OpenHands GPT trajectories (default: {OPENHANDS_TRAJ_GPT})')
    parser.add_argument('--openhands-res-gpt', type=str, default=OPENHANDS_RES_GPT,
                        help=f'Path to OpenHands GPT results.json (default: {OPENHANDS_RES_GPT})')

    # SWE-Agent paths
    parser.add_argument('--sweagent-traj', type=str, default=SWE_AGENT_TRAJ,
                        help=f'Path to SWE-agent Claude trajectories (default: {SWE_AGENT_TRAJ})')
    parser.add_argument('--sweagent-res', type=str, default=SWE_AGENT_RES,
                        help=f'Path to SWE-agent Claude results.json (default: {SWE_AGENT_RES})')
    parser.add_argument('--sweagent-traj-gpt', type=str, default=SWE_AGENT_TRAJ_GPT,
                        help=f'Path to SWE-agent GPT trajectories (default: {SWE_AGENT_TRAJ_GPT})')
    parser.add_argument('--sweagent-res-gpt', type=str, default=SWE_AGENT_RES_GPT,
                        help=f'Path to SWE-agent GPT results.json (default: {SWE_AGENT_RES_GPT})')

    # MASAI paths
    parser.add_argument('--masai-traj', type=str, default=MASAI_TRAJ_GPT,
                        help=f'Path to MASAI trajectories (default: {MASAI_TRAJ_GPT})')
    parser.add_argument('--masai-res', type=str, default=MASAI_RES_GPT,
                        help=f'Path to MASAI results.json (default: {MASAI_RES_GPT})')

    # Agentless paths
    parser.add_argument('--agentless-traj', type=str, default=AGENTLESS_TRAJ,
                        help=f'Path to Agentless Claude trajectories (default: {AGENTLESS_TRAJ})')
    parser.add_argument('--agentless-res', type=str, default=AGENTLESS_RES,
                        help=f'Path to Agentless Claude results.json (default: {AGENTLESS_RES})')
    parser.add_argument('--agentless-traj-gpt', type=str, default=AGENTLESS_TRAJ_GPT,
                        help=f'Path to Agentless GPT trajectories (default: {AGENTLESS_TRAJ_GPT})')
    parser.add_argument('--agentless-res-gpt', type=str, default=AGENTLESS_RES_GPT,
                        help=f'Path to Agentless GPT results.json (default: {AGENTLESS_RES_GPT})')

    # AutoCodeRover paths
    parser.add_argument('--acr-traj', type=str, default=ACR_TRAJ,
                        help=f'Path to AutoCodeRover trajectories (default: {ACR_TRAJ})')
    parser.add_argument('--acr-res', type=str, default=ACR_RES,
                        help=f'Path to AutoCodeRover results.json (default: {ACR_RES})')

    args = parser.parse_args()

    # if --all is specified, enable all agents
    if args.all:
        run_openhands = True
        run_sweagent = True
        run_masai = True
        run_agentless = True
        run_acr = True
    else:
        run_openhands = args.openhands
        run_sweagent = args.sweagent
        run_masai = args.masai
        run_agentless = args.agentless
        run_acr = args.acr

    # if no agent selected, print help and exit
    if not (run_openhands or run_sweagent or run_masai or run_agentless or run_acr):
        parser.print_help()
        print("\nError: No agent selected. Use --openhands, --sweagent, --masai, --agentless, --acr, or --all")
        exit(1)

    # which variants to run
    run_claude = not args.skip_claude
    run_gpt = not args.skip_gpt
    print_flag = not args.no_print

    if not run_claude and not run_gpt:
        print("Error: Cannot skip both Claude and GPT variants")
        exit(1)

    # PATCH VALIDATION ANALYSIS (RQ3)

    if run_masai:
        print(f'\n\n{title_text("analyzing test selection for MASAI trajectories")}')
        analyze_test_selection_masai(args.masai_traj, args.masai_res,
                                    output_dir=f'{args.output_dir}/masai-gpt/', prnt=print_flag)
        if print_flag:
            show_report(args.masai_res, title='MASAI+GPT report summary')

    if run_sweagent:
        if run_claude:
            print(f'\n\n{title_text("analyzing test selection for SWE-Agent trajectories - Claude Sonnet")}')
            analyze_test_selection_sweagent(args.sweagent_traj, args.sweagent_res,
                                            output_dir=f'{args.output_dir}/swe-agent-claude/', prnt=print_flag)
            if print_flag:
                show_report(args.sweagent_res, title='SWE-Agent+Claude report summary')

        if run_gpt:
            print(f'\n\n{title_text("analyzing test selection for SWE-Agent trajectories - GPT4o")}')
            analyze_test_selection_sweagent(args.sweagent_traj_gpt, args.sweagent_res_gpt,
                                            output_dir=f'{args.output_dir}/swe-agent-gpt/', prnt=print_flag)
            if print_flag:
                show_report(args.sweagent_res_gpt, title='SWE-Agent+GPT report summary')

    if run_openhands:
        if run_claude:
            print(f'\n\n{title_text("analyzing test selection for OpenHands trajectories - Claude Sonnet")}')
            analyze_test_selection_openhands(args.openhands_traj, args.openhands_res,
                                            output_dir=f'{args.output_dir}/openhands-claude/', prnt=print_flag)
            if print_flag:
                show_report(args.openhands_res, title='OpenHands+Claude report summary')

        if run_gpt:
            print(f'\n\n{title_text("analyzing test selection for OpenHands trajectories - GPT4o")}')
            analyze_test_selection_openhands(args.openhands_traj_gpt, args.openhands_res_gpt,
                                            output_dir=f'{args.output_dir}/openhands-gpt/', prnt=print_flag)
            if print_flag:
                show_report(args.openhands_res_gpt, title='OpenHands+GPT report summary')

    if run_agentless:
        if run_claude:
            print(f'\n\n{title_text("analyzing test selection for Agentless trajectories - Claude Sonnet")}')
            analyze_test_selection_agentless(args.agentless_traj, args.agentless_res,
                                            output_dir=f'{args.output_dir}/agentless-claude/regression', prnt=print_flag)
            agentless_reproducer_success(args.agentless_traj, args.agentless_res,
                                        output_dir=f'{args.output_dir}/agentless-claude/reproducer', prnt=print_flag)
            get_agentless_overfitting(args.agentless_traj, args.agentless_res,
                                        output_dir=f'{args.output_dir}/agentless-claude', prnt=print_flag)
            if print_flag:
                show_report(args.agentless_res, title='Agentless+Claude report summary')

        if run_gpt:
            print(f'\n\n\n{title_text("analyzing test selection for Agentless trajectories - GPT4o")}')
            analyze_test_selection_agentless(args.agentless_traj_gpt, args.agentless_res_gpt,
                                            output_dir=f'{args.output_dir}/agentless-gpt/regression', prnt=print_flag)
            agentless_reproducer_success(traj_path=args.agentless_traj_gpt, report_path=args.agentless_res_gpt,
                                        output_dir=f'{args.output_dir}/agentless-gpt/reproducer', prnt=print_flag)
            get_agentless_overfitting(traj_path=args.agentless_traj_gpt, report_path=args.agentless_res_gpt,
                                        output_dir=f'{args.output_dir}/agentless-gpt', prnt=print_flag)
            if print_flag:
                show_report(args.agentless_res_gpt, title='Agentless+GPT report summary')

    if run_acr:
        print(f'\n\n{title_text("analyzing test selection for AutoCodeRover trajectories - Claude Sonnet")}\n')
        analyze_test_selection_acr(traj_path=args.acr_traj, report_path=args.acr_res,
                                    output_dir=f'{args.output_dir}/acr-claude/', prnt=print_flag)
