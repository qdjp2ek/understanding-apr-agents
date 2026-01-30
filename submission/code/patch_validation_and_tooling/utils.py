import os
import json
import re
import copy
import inspect
from enum import Enum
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

########################
# AGENT ACTION CLASSES #
########################

class AgentAction:

    def __init__(self, agent: str, raw_action: str, **kwargs):
        self.agent = agent
        self.raw_action = raw_action
        self.idx = kwargs.get('idx')
        self.observation = kwargs.get('observation')
        if kwargs.get('bash_action'):
            self.agent_bash_action = BashCommandType(kwargs.get('bash_action'))
        else:
            self.agent_bash_action = None

class OpenHandsAction(AgentAction):

    action_types = ('execute_bash', 'str_replace_editor', 'think', 'finish', 'other')
    action_categories = ('file_viewer', 'search_tools', 'file_editor', 'submit', 'bash', 'other')

    def __init__(self, action_type: str, raw_action: str, **kwargs):
        super().__init__('openhands', raw_action, **kwargs)
        self.command = kwargs.get('arg_dict')
        if action_type not in self.action_types:
            self.action_type = 'other'
            print(action_type)
        else:
            self.action_type = action_type
        self.action_category = self.type_to_category()

    @classmethod
    def from_p_command(cls, action_dict: dict):
        return cls(
            action_dict.get('action_type'), raw_action=action_dict.get('full_command'),
            observation=action_dict.get('observation'), idx=action_dict.get('idx'),
            bash_action=action_dict.get('bash_action'), arg_dict=action_dict.get('arg_dict')
        )

    def type_to_category(self):
        if self.action_type == 'execute_bash':
            return 'bash'
        if self.action_type == 'finish':
            return 'submit'
        if self.action_type == 'other' or self.action_type == 'think':
            return 'other'
        if self.action_type == 'str_replace_editor':
            if self.command['command'] == 'view':
                return 'file_viewer'
            else:
                return 'file_editor'

class SWEAgentAction(AgentAction):

    action_types = (
        'open', 'goto', 'scroll_down', 'scroll_up', # file viewer
        'search_file', 'search_dir', 'find_file',   # search tools
        'edit', 'end_of_edit', 'create',            # file editing
        'submit',                                   # task complete
        'other'                                     # other (bash commands)
    )
    action_categories = ('file_viewer', 'search_tools', 'file_editor', 'submit', 'bash', 'other')

    def __init__(self, action_type: str, raw_action: str, **kwargs):
        super().__init__('sweagent', raw_action, **kwargs)
        self.state = kwargs.get('state')
        if action_type not in self.action_types:
            self.action_type = 'other'
        else:
            self.action_type = action_type
        self.action_category = self.type_to_category(self.action_type)

    @classmethod
    def from_trajectory_event(cls, event: dict):
        cmd_type = event.get('action').split(' ')[0].strip()
        return cls(cmd_type, event.get('action'), observation=event.get('observation'), state=event.get('state'))

    @classmethod
    def type_to_category(cls, action_type: str):
        if action_type in ['open', 'goto', 'scroll_down', 'scroll_up']:
            return 'file_viewer'
        if action_type in ['search_file', 'search_dir', 'find_file']:
            return 'search_tools'
        if action_type in ['edit', 'end_of_edit', 'create']:
            return 'file_editor'
        if action_type in ['other']:
            return 'bash'
        return action_type

    def action_category(self) -> str:
        return self.type_to_category(self.action_type)

class MASAIAction(AgentAction):

    action_types = ('read', 'list', 'write', 'command', 'edit', 'add', 'done', 'other')
    action_categories = ('file_viewer', 'search_tools', 'file_editor', 'submit', 'bash', 'other')

    def __init__(self, action_type: str, raw_action: str, **kwargs):
        super().__init__('masai', raw_action, **kwargs)
        if action_type not in self.action_types:
            self.action_type = 'other'
        else:
            self.action_type = action_type
        self.raw_commands = kwargs.get('raw_cmds')
        self.sub_agent = kwargs.get('subagent')
        self.file = kwargs.get('file')
        self.action_category = self.type_to_category(self.action_type)

    @classmethod
    def from_log_event(cls, log_lines: list, obs_txt: str, subagent: str, idx: int|None=None):
        action_type, raw_cmds, filepath = None, None, None
        build_cmd = []
        for line in log_lines:
            line = line.strip()
            if line.startswith('<file>'):
                filepath = line.removeprefix('<file>').removesuffix('</file>')
            elif line.startswith('<action>'):
                # do not collect second action if agent included two actions
                if action_type is not None:
                    continue
                action_type = line.removeprefix('<action>').removesuffix('</action>').strip().lower()
            elif line.startswith('<command>') and action_type=='command':
                raw_cmd = line.removeprefix('<command>').removesuffix('</command>').strip()
                if raw_cmd:
                    raw_cmds = [raw_cmd]
                else:
                    build_cmd = ['']
            elif line.startswith('</command>'):
                raw_cmds = [x for x in build_cmd if x]
                build_cmd = []
            elif len(build_cmd) > 0:
                build_cmd.append(line)
        if action_type == 'done':
            obs_txt = ''
        return cls(action_type=action_type, raw_action='\n'.join(log_lines), observation=obs_txt, idx=idx, raw_cmds=raw_cmds, subagent=subagent, file=filepath)

    @classmethod
    def type_to_category(cls, action_type: str):
        if action_type == 'read':
            return 'file_viewer'
        if action_type == 'list':
            return 'search_tools'
        if action_type == 'write':
            return 'file_editor'
        if action_type == 'command':
            return 'bash'
        if action_type == 'done':
            return 'submit'
        else:
            return 'other'

class BashCommandType(Enum):
    RUN = 1
    GREP = 2
    CAT = 3
    SED = 4
    LS = 5
    MV = 6
    RM = 7
    FIND = 8
    PIP = 9
    GIT = 10
    ECHO = 11
    OTHER = 12
    CP = 13
    TOUCH = 14
    CHMOD = 15
    WC = 16
    HEAD = 17
    TAIL = 18
    CD = 19
    MKDIR = 20
    CURL = 21
    WGET = 22

    @classmethod
    def all_categories(cls):
        return ['RUN', 'GREP', 'FIND', 'CAT', 'HEAD', 'TAIL', 'SED', 'RM', 'TOUCH', 'CHMOD', 'MV', 'CP', 'LS', 'PIP', 'ECHO', 'GIT', 'WC', 'CD', 'MKDIR', 'CURL', 'WGET', 'OTHER']

    @classmethod
    def from_p_command(cls, parsed_command: str, path: str):
        """Return CmdActionType object depending on bash command specified in `parsed_command`"""

        # map command prefixes to categories:
        cmd_map = {
            'python': cls.RUN, './': cls.RUN, 'pytest': cls.RUN, 'pylint': cls.RUN, 'bin/test': cls.RUN, 'tox': cls.RUN, 'django-admin': cls.RUN,
            'grep': cls.GREP, 'egrep': cls.GREP,
            'cat': cls.CAT, 'head': cls.HEAD, 'tail': cls.TAIL,
            'sed': cls.SED,
            'ls': cls.LS, 'wc': cls.WC,
            'mv': cls.MV, 'cp': cls.CP,
            'rm': cls.RM, 'touch': cls.TOUCH, 'chmod': cls.CHMOD,
            'find': cls.FIND,
            'pip': cls.PIP,
            'git': cls.GIT,
            'echo': cls.ECHO,
            'cd': cls.CD,
            'mkdir': cls.MKDIR,
            'curl': cls.CURL,
            'wget': cls.WGET,
        }
        python_suffixes = ['python [FILEPATH]', 'python3 [FILEPATH]', 'python -m pytest [FILEPATH]', 'python3 -m pytest [FILEPATH]']

        # check cateogry of `parsed_command`
        matched, p_cmd = False, parsed_command
        if p_cmd.startswith('sudo'):
            p_cmd = p_cmd.split(' ', maxsplit=1)[-1].strip()
        if p_cmd.startswith('PYTHONPATH='):
            p_cmd = p_cmd.split(' ', maxsplit=1)[-1].strip()
        if p_cmd.startswith('DJANGO_SETTINGS_MODULE='):
            p_cmd = p_cmd.split(' ', maxsplit=1)[-1].strip()
        for prefix, cmd_type in cmd_map.items():
            if p_cmd.startswith(prefix):
                return cls(cmd_type)

        # `p_cmd` did not match any prefix
        if 'python' in p_cmd:
            for x in python_suffixes:
                if x.replace('[FILEPATH]', path) in p_cmd:
                    return cls(cls.RUN)
        # `p_cmd` did not match any category
        return cls(cls.OTHER)

class AgentBashRunCommand:

    def __init__(self, raw_command: str, raw_output: str, task_id: str, agent: str):
        self.raw_command = raw_command
        self.raw_output = raw_output
        self.task_id = task_id
        self.agent = agent
        self.parsed_commands = []
        parsed_commands = self.parse_raw_command_simple(raw_command)
        for x in parsed_commands:
            cmd_type = BashCommandType.from_p_command(x, '')
            if cmd_type == BashCommandType.RUN:
                path = self.parse_path(x, cmd_type)
                if isinstance(path, list):
                    for test_path in path:
                        self.parsed_commands.append((x, test_path, cmd_type))
                elif self._test_path(path, x):
                    self.parsed_commands.append((x, path, cmd_type))
        self.exit_code = self.parse_exit_code()

    def _test_path(self, path: str, command: str):
        """Return True or False indicating if path is for a test file"""

        other_run_format = ['runtests.py', 'python -m unittest', 'python manage.py test', 'django-admin test', 'python -m django test']

        if path and 'setup.py' not in path:
            return True
        if any(x in command for x in other_run_format):
            return True
        return False

    def parse_exit_code(self):
        """Parse `self.raw_output` to see if action was completed successfully.
        Returns updated/populated value of `self.exit_code`
        """

        if not self.raw_output:
            return None
        if self.agent == 'masai':
            if self.raw_output.startswith('Command action failed.'):
                try:
                    error_code = int(self.raw_output.split('\n')[0].removeprefix('Command action failed. Error code:').strip())
                except:
                    error_code = -1
                    pass
            else:
                error_code = 0
            self.exit_code = error_code
            return error_code

        elif self.agent == 'openhands':
            output_ln = self.raw_output.split('\n')[-1]
            try:
                exit_code = int(output_ln.removeprefix(f'[Command finished with exit code ').removesuffix(']'))
            except:
                exit_code = "unknown"
                # print(f'\nunknown exit code:\n\t{self.raw_output}')
            return exit_code

        elif self.agent == 'sweagent':

            error_message_prefixes = [
                'Error message:',
                'Traceback (most recent call last)',
                'Request failed with error',
                'ERROR:',
                'Error processing line',
            ]
            error_message_suffixes = [
                'Status code/error:',
                'ERROR:',
                'EXECUTION TIMED OUT',
                'IndentationError:',
            ]
            success_message_prefixes = [
                'Success',
                'Script completed',
                'All tests completed',
                'All tests passed',
            ]

            output_lns = self.raw_output.split('\n')
            output_lns = [x for x in output_lns if x]

            for prefix in success_message_prefixes:
                if output_lns[0].startswith(prefix) or output_lns[-1].startswith(prefix):
                    return 0

            if '[Errno ' in self.raw_output:
                errno_ln = [x for x in output_lns if '[Errno ' in x][0]
                errno = int(errno_ln.split('[Errno ', maxsplit=1)[-1].split(']')[0])
                assert errno != 0
                return errno
            if 'ERROR: file or directory not found' in self.raw_output or 'errors during collection' in self.raw_output:
                return 1
            for prefix in error_message_prefixes:
                if output_lns[0].strip().startswith(prefix):
                    return 1
            for suffix in error_message_suffixes:
                if output_lns[-1].strip().startswith(suffix):
                    return 1
            if 'Traceback (most recent call last)' in self.raw_output:
                return 1
            if 'Internet access disabled' in self.raw_output:
                if "no tests ran in" in self.raw_output or "passed" not in output_lns[-1]:
                    return 1

            return 0

        return None

    @classmethod
    def parse_raw_command_simple(cls, raw_command: str) -> list[str]:
        """Parse a raw agent-run bash command into list of strings, separating multiple commands if necessary"""

        res = []
        raw_command = raw_command.strip().removesuffix(';').strip()
        if ' | ' in raw_command and ' && ' in raw_command:
            split_commands = [x for x in raw_command.split(' | ') if x]
            for cmd in split_commands:
                if ' && ' in cmd:
                    res += [x for x in cmd.split(' && ') if x]
                else:
                    res.append(cmd)
        elif ' | ' in raw_command:
            res = [x for x in raw_command.split(' | ') if x]
        elif ' && ' in raw_command:
            res = [x for x in raw_command.split(' && ') if x]
        else:
            res = [raw_command]

        return res

    def parse_path(self, command: str, action_type):
        """Use regex to check if filepaths are in command. Returns filepath(s) if applicable."""

        path_pattern = re.compile(
            r"""(?:['"])?               # optional opening quote
                (?P<path>               # named group
                    (?:\./|\.\./|/)?    # optional relative/absolute path
                    (?:[\w.-]+/)*       # zero or more directories
                    [\w.-]+\.\w+        # filename with extension
                )
                (?:['"])?               # optional closing quote
            """,
            re.VERBOSE,
        )

        path_candidates, _command = [], command

        path_match = path_pattern.search(command.strip())
        while path_match:
            filepath = path_match.group('path')
            if filepath.endswith('.py'):
                if filepath.startswith('/'):
                    path_candidates.append(filepath.split('/', maxsplit=3)[-1])
                else:
                    path_candidates.append(filepath)
            _command = _command.split(filepath, maxsplit=1)[-1]
            path_match = path_pattern.search(_command.strip())

        if len(path_candidates) == 1:
            path_cand = path_candidates[0]
            return path_cand

        if len(path_candidates) > 1:
            task_repo = self.task_id.split('__')[-1].rsplit('-', maxsplit=1)[0]
            _path_candidates = []
            for x in path_candidates:
                if task_repo in x and self._test_path(x, '') and x not in _path_candidates:
                    _path_candidates.append(x)

            if len(_path_candidates) == 1:
                path_cand = _path_candidates[0]
                return path_cand

            elif len(_path_candidates) > 1:
                return _path_candidates

        return None

#####################################
# TRAJECTORY PARSING AND COLLECTION #
#####################################

def collect_context_openhands(trajectory_path: str, task_id: str):
    """Helper function for `collect_trajectory_context` specifically for input_type='multi_swe_traj'"""

    frame_info = inspect.getframeinfo(inspect.currentframe())
    func_name, file_name = frame_info.function, frame_info.filename

    trajectory_path = os.path.join(trajectory_path, task_id)
    if not os.path.isdir(trajectory_path):
        raise FileNotFoundError(f'{file_name}:{func_name} trajectory path for task id {task_id} expected to be a directory\n\tpath {trajectory_path} not found or not a directory')
    files = os.listdir(trajectory_path)
    assert len(files) == 1, f'{file_name}:{func_name}\n\tMultiple trajectory paths found for task id {task_id}, expected only one:\n\t{trajectory_path}'

    trajectory_file = os.path.join(trajectory_path, files[0])
    with open(trajectory_file, 'r') as f:
        agent_traj = json.load(f)

    # handle different structures of Claude-Sonnet and GPT-4o trajectories
    if 'Claude' in files[0]:
        fnc_messages = agent_traj['fncall_messages']
        fnc_messages.append(agent_traj['fncall_response']['choices'][0]['message'])
    else:
        assert 'GPT-4o' in files[0], f'"Claude" not in filename, so expected "GPT-4o" to be in filename for {task_id} trajectory\n\tTrajectory file: {trajectory_file}'
        fnc_messages = agent_traj['messages']
        fnc_messages.append(agent_traj['response']['choices'][0]['message'])

    action_entry_buf, all_actions = [], []
    idx = 0
    for msg in fnc_messages:
        entries = _message_to_action_obs(msg, task_id)
        if not entries:
            continue

        for entry in entries:
            if entry['role'] == 'assistant' and entry['action_type'] == 'finish':
                d = {
                    'action_type': entry['action_type'],
                    'arg_dict': entry['arg_dict'],
                    'full_command': entry['raw'],
                }
                action = OpenHandsAction.from_p_command(d)
                action.idx = idx
                idx += 1
                all_actions.append(action)

            elif entry['role'] == 'assistant':
                # process new action
                action_entry_buf.append(entry)

            elif entry['role'] == 'tool':
                # process new observation and pair with associated action
                if len(action_entry_buf) == 0:
                    continue
                # find associated action entry
                action_entry = None
                for action_cursor in action_entry_buf:
                    if action_cursor['tool_call_id'] == entry['tool_call_id']:
                        action_entry = action_cursor
                        break
                if action_entry:
                    action_entry_buf.remove(action_entry)
                    if action_entry['action_type'] == 'execute_bash':
                        actions = _collect_from_all_cmd_action_pair(action_entry, entry, split=False)
                        for x in actions:
                            x.idx = idx
                            idx += 1
                            all_actions.append(x)
                    elif action_entry['action_type'] == 'str_replace_editor':
                        action = _collect_from_file_action_pair(action_entry, entry)
                        action.idx = idx
                        idx += 1
                        all_actions.append(action)
                    else:
                        d = {
                            'action_type': action_entry['action_type'],
                            'observation': entry['raw'],
                            'arg_dict': action_entry['arg_dict'],
                            'full_command': action_entry['raw'],
                        }
                        action = OpenHandsAction.from_p_command(d)
                        action.idx = idx
                        idx += 1
                        all_actions.append(action)

    return all_actions

def _message_to_action_obs(message: dict, task_id: str):
    """Helper for `collect_context_openhands` to parse """

    frame_info = inspect.getframeinfo(inspect.currentframe())
    func_name, file_name = frame_info.function, frame_info.filename

    role = message['role']
    if isinstance(message['content'], list):
        # handle structure of GPT-4o trajectories
        assert len(message['content']) == 1
        raw_message_content = message['content'][0]['text']
    else:
        # handle structure of Claude-Sonnet trajectories
        raw_message_content = message['content']

    if role == 'assistant' and message.get('tool_calls'):
        # parse assistant actions
        tool_calls = message['tool_calls']
        action_entries = []
        for tool_call in tool_calls:
            action_type = tool_call['function']['name']
            if action_type in ['think', 'finish']:
                action_entry = {
                    'role': role,
                    'action_type': action_type,
                    'raw': raw_message_content,
                    'tool_call_id': tool_call['id'],
                    'raw_args': tool_call['function']['arguments'],
                }
                arg_dict = json.loads(tool_call['function']['arguments'])
                action_entry['arg_dict'] = arg_dict
                action_entry['command'] = arg_dict.get('command', "")
                action_entries.append(action_entry)
            elif action_type in ['execute_bash', 'str_replace_editor']:
                action_entry = {
                    'role': role,
                    'action_type': action_type,
                    'raw': raw_message_content,
                    'tool_call_id': tool_call['id'],
                    'func_name': tool_call['function']['name'],
                    'raw_args': tool_call['function']['arguments'],
                }

                # handle malformed string dictionaries from GPT4o trajectories
                try:
                    arg_dict = json.loads(tool_call['function']['arguments'])
                except Exception as e:
                    print(f'{file_name}:{func_name}: fixing malformed trajectory for task {task_id}')
                    arg_dict_str = tool_call['function']['arguments']
                    arg_dict_str += '\"}'
                    arg_dict = json.loads(arg_dict_str)
                    print(f'\tsuccess.')

                action_entry['arg_dict'] = arg_dict
                action_entry['command'] = arg_dict.get('command', "")
                action_entries.append(action_entry)
            else:
                # unknown action type
                if tool_call['function']['name'] == 'browser':
                    print('WARNING: `browser` tool used')
                    continue
                raise Warning(f'{file_name}:{func_name}: Agent action UNKNOWN (action_type: {action_type})\n{json.dumps(tool_call, indent=4)}\n\n')

        return action_entries

    elif role == 'tool':
        tool_output = raw_message_content
        tool_call_id = message['tool_call_id']
        tool_name = message['name']
        obs_entry = {
            'role': role,
            'raw': tool_output,
            'tool_call_id': tool_call_id,
            'func_name': tool_name
        }
        if tool_name == 'execute_bash':
            tool_output_ln = tool_output.strip().split('\n')[-1]
            exit_code = None
            try:
                exit_code = int(tool_output_ln.removeprefix(f'[Command finished with exit code ').removesuffix(']'))
            except:
                exit_code = "unknown"
            obs_entry['exit_code'] = exit_code
        elif tool_output.strip().startswith('ERROR'):
            obs_entry['exit_code'] = 1
        else:
            obs_entry['exit_code'] = 0

        return [obs_entry]

    return None

def collect_commands(trajectory_path: str, task_ids: list[str]=[]):
    """Collect and process all commands run by `execute_bash` agent tool"""

    frame_info = inspect.getframeinfo(inspect.currentframe())
    func_name, file_name = frame_info.function, frame_info.filename

    if not os.path.exists(trajectory_path):
        raise FileNotFoundError(f'{file_name}:{func_name} trajectory path {trajectory_path} not found')
    if not task_ids:
        task_ids = all_swe_verified_ids()

    out = {}
    for task in task_ids:
        out[task] = collect_commands_multiswe(trajectory_path, task)
    return out

def collect_commands_multiswe(trajectory_path: str, task_id: str):
    """Helper for `collect_commands` to collect all agent-run bash commands for multi-swe agent trajectories"""

    frame_info = inspect.getframeinfo(inspect.currentframe())
    func_name, file_name = frame_info.function, frame_info.filename

    if not trajectory_path.removesuffix('/').endswith(task_id):
        trajectory_path = os.path.join(trajectory_path, task_id)
    files = os.listdir(trajectory_path)
    assert len(files) == 1, f'{file_name}:{func_name}\n\tMultiple trajectory paths found for task id {task_id}, expected only one:\n\t{trajectory_path}'
    trajectory_file = os.path.join(trajectory_path, files[0])
    with open(trajectory_file, 'r') as f:
        fnc_messages = json.load(f)['fncall_messages']

    action_entry_buf, processed_cmds = [], []
    idx = 0
    for msg in fnc_messages:

        # parse agent turns with action type CmdRunAction
        if msg['role'] == 'assistant' and msg.get('tool_calls'):
            tool_calls = msg['tool_calls']
            for tool_call in tool_calls:
                action_type = tool_call['function']['name']
                if action_type != 'execute_bash':
                    continue
                action_entry = {
                    'role': msg['role'],
                    'action_type': 'execute_bash',
                    'raw': msg['content'],
                    'tool_call_id': tool_call['id'],
                    'func_name': tool_call['function']['name'],
                    'raw_args': tool_call['function']['arguments'],
                }
                arg_dict = json.loads(tool_call['function']['arguments'])
                action_entry['arg_dict'] = arg_dict
                action_entry['command'] = arg_dict.get('command', "")
                if not action_entry['command']:
                    continue
                action_entry_buf.append(action_entry)

        # parse tool output/observations from agent invocations of CmdRunAction
        elif msg['role'] == 'tool' and msg['name'] == 'execute_bash':
            tool_output = msg['content']
            tool_output_ln = tool_output.strip().split('\n')[-1]
            try:
                exit_code = int(tool_output_ln.removeprefix(f'[Command finished with exit code ').removesuffix(']'))
            except:
                exit_code = "unknown"
            obs_entry = {
                'role': msg['role'],
                'raw': msg['content'],
                'tool_call_id': msg['tool_call_id'],
                'func_name': msg['name'],
                'exit_code': exit_code
            }

            # find associated agent action
            action_entry = None
            for action_cursor in action_entry_buf:
                if action_cursor['tool_call_id'] == obs_entry['tool_call_id']:
                    action_entry = action_cursor
                    break
            if action_entry:
                action_entry_buf.remove(action_entry)
                p_cmds = _collect_from_all_cmd_action_pair(action_entry, obs_entry)
                for cmd in p_cmds:
                    cmd.idx = idx
                    idx += 1
                    processed_cmds.append(cmd)

    return processed_cmds

def _collect_from_file_action_pair(action: dict, observation: dict):
    """Parse CmdRunAction and CmdOutputObservation and collect context files"""

    cmd_info = {
        'action_type': action['action_type'],
        'observation': observation['raw'],
        'arg_dict': action['arg_dict'],
        'full_command': action['raw'],
    }
    agent_command = OpenHandsAction.from_p_command(cmd_info)
    return agent_command

def _collect_from_all_cmd_action_pair(action: dict, observation: dict, split: bool=True):
    """Parse CmdRunAction and CmdOutputObservation and collect context files"""

    # parse CmdRunAction message and any named files from CmdRunAction message
    processed_cmds = []
    if split:
        split_cmds = [x.strip().removeprefix('\\').strip() for x in action['command'].split(' && ')]
    else:
        split_cmds = [action['command'].strip()]
    tool_out_lines = observation['raw'].strip().split('\n')
    cmd_out = '\n'.join(tool_out_lines[:-4])

    for cmd in split_cmds:
        if not cmd:
            continue
        cmd_info = {
            'action_type': action['action_type'],
            'full_command': action['command'],
            'command': cmd,
            'observation': observation['raw'],
        }

        cmd_type = BashCommandType.from_p_command(cmd, '')
        cmd_info['bash_action'] = cmd_type

        agent_command = OpenHandsAction.from_p_command(cmd_info)
        processed_cmds.append(agent_command)

    return processed_cmds

def collect_actions_openhands(traj_path: str, task_ids: list[str]=[], skip_ids: list[str]=[]):
    """Collect breakdown of all agent actions for multi-swe-bench OpenHands trajectories"""

    frame_info = inspect.getframeinfo(inspect.currentframe())
    func_name, file_name = frame_info.function, frame_info.filename

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    actions_by_task, agent_files_by_task = {}, {}
    for task_id in task_ids:

        all_actions = collect_context_openhands(trajectory_path=traj_path, task_id=task_id)
        actions_by_task[task_id] = all_actions

        # parse agent-made files
        agent_made_files = []
        for action in all_actions:
            if action.action_category == 'file_editor' and action.command['command'] == 'create':
                filepath = action.command['path']
                if filepath.startswith('/'):
                    filepath = filepath.split('/', maxsplit=3)[-1]
                agent_made_files.append(filepath)

        agent_files_by_task[task_id] = agent_made_files

    return actions_by_task, agent_files_by_task

def collect_actions_sweagent(traj_path: str, task_ids: list[str]=[], skip_ids: list[str]=[]):

    frame_info = inspect.getframeinfo(inspect.currentframe())
    func_name, file_name = frame_info.function, frame_info.filename

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    actions_by_task, agent_files_by_task = {}, {}
    for task_id in task_ids:

        actions, agent_files = [], []

        trajectory_f = os.path.join(traj_path, f'{task_id}.traj')
        if not os.path.isfile(trajectory_f):
            # print(f'\n{func_name}: trajectory file for task id {task_id} not found: {trajectory_f}')
            # django__django-12193, django__django-13741, sphinx-doc__sphinx-8269, sympy__sympy-21847
            continue
        with open(trajectory_f, 'r') as f:
            agent_traj = json.load(f)['trajectory']

        for idx, event in enumerate(agent_traj):
            action = SWEAgentAction.from_trajectory_event(event)
            action.idx = idx
            actions.append(action)

            if action.action_type == 'create':
                filepath = action.raw_action.strip().removeprefix('create').strip()
                if filepath.startswith('/'):
                    filepath = filepath.split('/', maxsplit=2)[-1]
                agent_files.append(filepath)

        actions_by_task[task_id] = actions
        agent_files_by_task[task_id] = agent_files

    return (actions_by_task, agent_files_by_task)

def masai_logs_to_events(traj_f: str, task_ids: list[str]=[], skip_ids: list[str]=[]):
    """Load and parse logs of MASAI trajectories into list of agent events"""

    prefix, suffix = '==========', '====='
    action_headings = ['Template Generation Agent Model response:', 'Test Case Reproducer Agent Model response:', 'Search Agent Model response:']
    observation_headings = ['Template Generation Agent Prompt:', 'Test Case Reproducer Agent Prompt:', 'Search Agent Prompt:']

    def _get_subagent(action):
        if any([('Template Generation Agent Model response:' in x) for x in action]):
            return 'TemplateGenerationAgent'
        if any([('Test Case Reproducer Agent Model response:' in x) for x in action]):
            return 'TestCaseReproducerAgent'
        if any([('Search Agent Model response:' in x) for x in action]):
            return 'SearchAgent'
        return None

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    events_by_task, new_files_by_task = {}, {}
    for task_id in task_ids:
        agent_actions, agent_files = [], []
        log_file = os.path.join(traj_f, f'{task_id}.log')
        with open(log_file, 'r') as f:
            log_lines = f.readlines()

        cur_event, cur_action, obs = [], [], []
        for idx, line in enumerate(log_lines):
            line = line.strip()

            if line.startswith(prefix) and any([line.endswith(heading) for heading in action_headings]):
                # start of new agent action
                cur_event = [line]

            elif line.startswith(prefix) and any([line.endswith(obs_heading) for obs_heading in observation_headings]):
                # start of new observation
                assert len(cur_event) == 0, f'MASAI trajectory {task_id}: error parsing log\n\tlog file: {log_file}\n\ttask_id: {task_id}\n\tlog line no: {idx}'
                if len(cur_action) == 0:
                    continue
                obs = [line]

            elif line == suffix and len(cur_event) > 0:
                # end of agent action
                cur_action = cur_event[:]
                cur_action.append(line)
                cur_event = []

            elif line == suffix and len(obs) > 0:
                # end of observation
                assert len(cur_action) > 0, f'MASAI trajectory {task_id}: error parsing observation (no corresponding action?)\n\tlog file: {log_file}\n\ttask_id: {task_id}\n\tlog line no: {idx}'
                obs.append(line)
                obs_str = '\n'.join(obs)
                subagent = _get_subagent(cur_action)
                agent_action = MASAIAction.from_log_event(cur_action, obs_str, subagent)

                if agent_action.action_type is not None:
                    agent_actions.append(agent_action)
                obs, cur_action = [], []

            # content lines of agent action/observation
            elif len(cur_event) > 0:
                cur_event.append(line)
            elif len(obs) > 0:
                obs.append(line)

        events_by_task[task_id] = agent_actions
        write_actions = [x for x in agent_actions if x.action_type == 'write']
        for x in write_actions:
            assert x.file is not None, f'MASAI trajectory: WRITE action without parsed filepath: {x.raw_action}'
            agent_files.append(x.file)
        new_files_by_task[task_id] = agent_files

    return events_by_task, new_files_by_task
