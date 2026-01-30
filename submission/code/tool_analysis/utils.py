import os
import json
from datasets import load_dataset

####################
# USEFUL FUNCTIONS #
####################

def title_text(title_str: str) -> str:
    """Add string border around text to make title format"""
    title_str = f'|| {title_str.strip()} ||'
    border = '=' * len(title_str)
    return '\n'.join([border, title_str, border])

def title2_text(title_str: str) -> str:
    """Add string border around text to make smaller title format"""
    title_str = title_str.strip()
    border = '=' * len(title_str)
    return '\n'.join([title_str, border])

def all_swe_verified_ids() -> list[str]:
    """Return a list of all task ids in the SWE-bench Verified dataset"""
    verified_dataset = load_dataset('princeton-nlp/SWE-bench_Verified', split='test')
    task_ids = verified_dataset['instance_id']
    assert len(task_ids) == 500, f'expected SWE-bench_Verified dataset to have 500 task ids, got {len(task_ids)}'
    return task_ids

def get_report(report_f: str, skip_ids: list[str]=[]) -> dict:
    """Parse a SWE-bench evaluation report and return a dictionary with the summarized results.

    Parameters
    ----------
    report_f : str
        Filepath of SWE-bench evaluation report.
    skip_ids : list[str], optional
        If provided, the task ids in `skip_ids` are excluded from the summarized report.

    Returns
    -------
    dict
        Dictionary with summarized results from specified SWE-bench evaluation report including
        lists of tasks categorized by the following: resolved, unresolved, error, empty patch
    """

    with open(report_f, 'r') as f:
        swe_report = json.load(f)
    ret_report = {}

    if 'resolved_ids' in swe_report.keys():
        ret_report['resolved_ids'] = [x for x in swe_report['resolved_ids'] if x not in skip_ids] if skip_ids else swe_report['resolved_ids']
    else:
        ret_report['resolved_ids'] = [x for x in swe_report['resolved'] if x not in skip_ids] if skip_ids else swe_report['resolved']

    if 'unresolved_ids' in swe_report.keys():
        ret_report['unresolved_ids'] = [x for x in swe_report['unresolved_ids'] if x not in skip_ids] if skip_ids else swe_report['unresolved_ids']
    else:
        ret_report['unresolved_ids'] = [x for x in all_swe_verified_ids() if x not in skip_ids and x not in ret_report['resolved_ids'] and x not in swe_report['no_logs']]

    if 'error_ids' in swe_report.keys() and 'empty_patch_ids' in swe_report.keys():
        ret_report['error_ids'] = [x for x in swe_report['error_ids'] if x not in skip_ids] if skip_ids else swe_report['error_ids']
        ret_report['empty_patch_ids'] = [x for x in swe_report['empty_patch_ids'] if x not in skip_ids] if skip_ids else swe_report['empty_patch_ids']
    elif 'empty_error_patch_ids' in swe_report.keys():
        ret_report['emtpy_error_patch_ids'] = [x for x in swe_report['empty_error_patch_ids'] if x not in skip_ids] if skip_ids else swe_report['empty_error_patch_ids']
    return ret_report

def tasks_by_difficulty(task_ids: list=[], skip_ids: list=[], verbose: bool=False) -> dict:
    """Return dictionary sorting SWE-bench_Verified tasks by difficulty level"""

    # load dataset
    verified_dataset = load_dataset('princeton-nlp/SWE-bench_Verified', split='test')
    if task_ids:
        verified_dataset = verified_dataset.filter(lambda x: x['instance_id'] in task_ids and x['instance_id'] not in skip_ids)
    elif skip_ids:
        verified_dataset = verified_dataset.filter(lambda x: x['instance_id'] not in skip_ids)

    # sort task ids by difficulty
    all_tasks = {
        'easy': verified_dataset.filter(lambda x: x['difficulty'] == '<15 min fix')['instance_id'],
        'moderate': verified_dataset.filter(lambda x: x['difficulty'] == '15 min - 1 hour')['instance_id'],
        'hard': verified_dataset.filter(lambda x: x['difficulty'] == '1-4 hours')['instance_id'],
        'very_hard': verified_dataset.filter(lambda x: x['difficulty'] == '>4 hours')['instance_id']
    }

    if verbose:
        print(f"\nEasy tasks: {len(all_tasks['easy'])}\nModerate tasks: {len(all_tasks['moderate'])}\nHard tasks: {len(all_tasks['hard'])}\nVery hard tasks: {len(all_tasks['very_hard'])}")

    return all_tasks

def _map_tasks_to_object(
    all_t, singlefile_t, multifile_t, easy_t, mod_t, hard_t, veryhard_t,
    resolved_t=None, unresolved_t=None, report_path: str=None,
    task_ids: list[str]=[], skip_ids: list[str]=[], add_count: bool=False
):
    """
    Map each task id in SWE-bench_Verified (or `task_ids`, excluding tasks in `skip_ids`) to which trackers
    they should be included in.
    If `add_count` is True (default: False), also add to each tracker a count of how many tasks map to it.
    """

    if not task_ids:
        task_ids = [x for x in all_swe_verified_ids() if x not in skip_ids]
    elif skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    task_by_diff = tasks_by_difficulty(verbose=False)
    if add_count:
        all_t['META.COUNT'] = len(task_ids)
        easy_t['META.COUNT'] = len([x for x in task_by_diff['easy'] if x in task_ids])
        mod_t['META.COUNT'] = len([x for x in task_by_diff['moderate'] if x in task_ids])
        hard_t['META.COUNT'] = len([x for x in task_by_diff['hard'] if x in task_ids])
        veryhard_t['META.COUNT'] = len([x for x in task_by_diff['very_hard'] if x in task_ids])

    if report_path:
        if resolved_t is None or unresolved_t is None:
            report_path = False
        report = get_report(report_path)
        resolved_ids, unresolved_ids = report['resolved_ids'], report['unresolved_ids']
        if add_count:
            resolved_t['META.COUNT'] = len([x for x in resolved_ids if x in task_ids])
            unresolved_t['META.COUNT'] = len([x for x in unresolved_ids if x in task_ids])

    ret_map = {}
    for task in task_ids:
        # collect relevant trackers for each task
        task_trackers = [all_t]

        if task in task_by_diff['easy']:
            task_trackers.append(easy_t)
        elif task in task_by_diff['moderate']:
            task_trackers.append(mod_t)
        elif task in task_by_diff['hard']:
            task_trackers.append(hard_t)
        else:
            task_trackers.append(veryhard_t)

        if report_path and task in resolved_ids:
            task_trackers.append(resolved_t)
        elif report_path and task in unresolved_ids:
            task_trackers.append(unresolved_t)

        ret_map[task] = task_trackers[:]

    return ret_map
