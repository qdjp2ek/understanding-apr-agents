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
)

OPENHANDS_TRAJ = '../experiments-main/evaluation/python/verified/20250329_OpenHands_Claude-3.5-Sonnet(Oct)/trajs/'
OPENHANDS_RES = '../experiments-main/evaluation/python/verified/20250329_OpenHands_Claude-3.5-Sonnet(Oct)/results/results.json'
AGENTLESS_TRAJ = '../experiments-main/evaluation/python/verified/20250329_Agentless_Claude-3.5-Sonnet(Oct)/trajs/'
AGENTLESS_RES = '../experiments-main/evaluation/python/verified/20250329_Agentless_Claude-3.5-Sonnet(Oct)/results/results.json'
SWE_AGENT_TRAJ = '../experiments-main/evaluation/python/verified/20250329_SWE-agent_Claude-3.5-Sonnet(Oct)/trajs/'
SWE_AGENT_RES = '../experiments-main/evaluation/python/verified/20250329_SWE-agent_Claude-3.5-Sonnet(Oct)/results/results.json'
MASAI_TRAJ = '../experiments-main/evaluation/python/verified/20240612_MASAI_gpt4o/trajs/'
MASAI_RES = '../experiments-main/evaluation/python/verified/20240612_MASAI_gpt4o/results/results.json'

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
            'python': cls.RUN, './': cls.RUN, 'pytest': cls.RUN, 'pylint': cls.RUN, 'bin/test': cls.RUN, 'tox': cls.RUN,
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
                elif self._test_path(path):
                    self.parsed_commands.append((x, path, cmd_type))
        self.exit_code = self.parse_exit_code()

    def _test_path(self, path: str):
        """Return True or False indicating if path is for a test file"""

        if path:
            if 'pytest' in self.task_id and 'testing' in path:
                return True
            elif 'pytest' not in self.task_id and 'test' in path:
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
                if task_repo in x and self._test_path(x) and x not in _path_candidates:
                    _path_candidates.append(x)

            if len(_path_candidates) == 1:
                path_cand = _path_candidates[0]
                return path_cand

            elif len(_path_candidates) > 1:
                return _path_candidates

        return None

def collect_multiswe_trajectory(trajectory_path: str, task_ids: list[str], verbose: bool=False):
    out = {}
    for task in task_ids:
        views_edits, cmds = collect_context_multiswe(trajectory_path, task, verbose)
        out[task] = [views_edits, cmds]
    return out

def collect_context_multiswe(trajectory_path: str, task_id: str):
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
    fnc_messages = agent_traj['fncall_messages']
    fnc_messages.append(agent_traj['fncall_response']['choices'][0]['message'])

    action_entry_buf, all_actions = [], []
    idx = 0
    for msg in fnc_messages:
        entries = _message_to_action_obs(msg)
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

def _message_to_action_obs(message: dict):
    """Helper for `collect_context_multiswe` to parse """

    frame_info = inspect.getframeinfo(inspect.currentframe())
    func_name, file_name = frame_info.function, frame_info.filename

    role = message['role']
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
                    'raw': message['content'],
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
                    'raw': message['content'],
                    'tool_call_id': tool_call['id'],
                    'func_name': tool_call['function']['name'],
                    'raw_args': tool_call['function']['arguments'],
                }
                arg_dict = json.loads(tool_call['function']['arguments'])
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
        tool_output = message['content']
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
                # print(f'DEBUG: {action_type}')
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
                # for x in p_cmds:
                #     x['idx'] = idx
                #     idx += 1
                # processed_cmds += p_cmds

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

def get_all_cmd_multiswe(traj_path: str, report_path: str='', task_ids: list[str]=[], skip_ids: list[str]=[], verbose: bool=True):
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

        print(f"\n\n{title_text('Single-File vs Multi-File Tasks')}")
        _display_cmd_type(singlefile_cat, f"Cmd Types: Single-File Tasks ({singlefile_cat['META.COUNT']})")
        _display_cmd_type(multifile_cat, f"Cmd Types: Multi-File Tasks ({multifile_cat['META.COUNT']})")

        print(f"\n\n{title_text('Tasks by Difficulty Level')}")
        _display_cmd_type(easy_cat, f"Cmd Types: Easy Tasks ({easy_cat['META.COUNT']})")
        _display_cmd_type(moderate_cat, f"Cmd Types: Moderate Tasks ({moderate_cat['META.COUNT']})")
        _display_cmd_type(hard_cat, f"Cmd Types: Hard Tasks ({hard_cat['META.COUNT']})")
        _display_cmd_type(veryhard_cat, f"Cmd Types: Very Hard Tasks ({veryhard_cat['META.COUNT']})")

        if report_path:
            print(f"\n\n{title_text('Resolved vs Unresolved Tasks')}")
            _display_cmd_type(resolved_cat, f"Cmd Types: Resolved Tasks ({resolved_cat['META.COUNT']})")
            _display_cmd_type(unresolved_cat, f"Cmd Types: Unresolved Tasks ({unresolved_cat['META.COUNT']})")

    # display transposed csv format
    print('\nall,singlefile,multifile,resolved,unresolved,easy,moderate,hard,veryhard')
    for key in BashCommandType.all_categories():
        row_str = str(cat_totals[key])
        for t in [singlefile_cat, multifile_cat, resolved_cat, unresolved_cat, easy_cat, moderate_cat, hard_cat, veryhard_cat]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')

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

        all_actions = collect_context_multiswe(trajectory_path=traj_path, task_id=task_id)
        actions_by_task[task_id] = all_actions

        # parse agent-made files
        agent_made_files = []
        for action in all_actions:
            if action.action_category == 'file_editor' and action.command['command'] == 'create':
                filepath = action.command['path']
                if filepath.startswith('/'):
                    filepath = filepath.split('/', maxsplit=3)[-1]
                agent_made_files.append(filepath)

            # elif action.action_category == 'bash':
            #     cmd_type = action.agent_bash_action
            #     if cmd_type == BashCommandType.TOUCH or cmd_type == BashCommandType.SED:
            #         print(f'{func_name} DEBUG: bash {cmd_type}\n\t{action.raw_action}')
            #         # agent_made_files.append()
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
                    # print(f'{action.raw_action.strip()} ({filepath})')
                agent_files.append(filepath)

        actions_by_task[task_id] = actions
        agent_files_by_task[task_id] = agent_files

    return (actions_by_task, agent_files_by_task)

def display_bash_cmds_sweagent(traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[]):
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
                # if command_type.name == 'OTHER':
                #     print(x)
                for tracker in task_to_trackers[task]:
                    tracker[command_type.name] += 1

    # display results (csv format)
    print('\nall,singlefile,multifile,resolved,unresolved,easy,moderate,hard,veryhard')
    for key in BashCommandType.all_categories():
        row_str = str(totals[key])
        for t in [singlefile, multifile, resolved, unresolved, easy, moderate, hard, veryhard]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')

def display_actions(agent: str, traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[]):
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
    print('\nBY ACTION\nall,singlefile,multifile,resolved,unresolved,easy,moderate,hard,veryhard')
    for key in action_types:
        row_str = str(totals[key])
        for t in [singlefile, multifile, resolved, unresolved, easy, moderate, hard, veryhard]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')

    # display results grouped by action category
    print('\nBY ACTION CATEGORY\nall,singlefile,multifile,resolved,unresolved,easy,moderate,hard,veryhard')
    for key in sorted(action_categories):
        row_str = str(totals_cat[key])
        for t in [singlefile_cat, multifile_cat, resolved_cat, unresolved_cat, easy_cat, moderate_cat, hard_cat, veryhard_cat]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')

def masai_logs_to_events(traj_f: str=MASAI_TRAJ, task_ids: list[str]=[], skip_ids: list[str]=[]):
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

def display_bash_cmds_masai(traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[]):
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
                # if command_type.name == 'OTHER':
                #     print(x)
                for tracker in task_to_trackers[task]:
                    tracker[command_type.name] += 1

    # display results (csv format)
    print('\nall,singlefile,multifile,resolved,unresolved,easy,moderate,hard,veryhard')
    for key in BashCommandType.all_categories():
        row_str = str(totals[key])
        for t in [singlefile, multifile, resolved, unresolved, easy, moderate, hard, veryhard]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')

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
            directives = [x.removesuffix('.py').removeprefix('tests/').replace('/', '.') for x in directives]

        gold_tests[task_id] = {
            'files': test_files,
            'directives': directives
        }

    return gold_tests

def analyze_test_selection_masai(traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[]):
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

    display_test_selection_stats_split(tests_by_task, report_path, task_ids, skip_ids)
    return tests_by_task

def analyze_test_selection_sweagent(traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[]):
    """Perform analysis of regression test selection for SWE-Agent trajectories"""

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    actions_by_task, agent_files_by_task = collect_actions_sweagent(traj_path, task_ids=task_ids, skip_ids=skip_ids)
    tests_by_task = {}

    for task_id in task_ids:
        if 'django' in task_id or 'sympy' in task_id or not actions_by_task.get(task_id):
            continue
        actions = actions_by_task[task_id]
        cmd_run_actions = [AgentBashRunCommand(x.raw_action.strip(), x.observation, task_id, 'sweagent') for x in actions if x.action_type == 'other']
        cmd_run_actions = [x for x in cmd_run_actions if x.parsed_commands]

        tests_by_task[task_id] = {
            'agent': cmd_run_actions,
            'agent_made': agent_files_by_task[task_id]
        }

    display_test_selection_stats_split(tests_by_task, report_path, task_ids, skip_ids)
    return tests_by_task

def analyze_test_selection_openhands(traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[]):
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
        # debug_actions = [x for x in cmd_run_actions if x.exit_code == "unknown"]
        # if debug_actions:
        #     print(f'\ndebug: {len(debug_actions)}')
        #     for x in debug_actions:
        #         print(f'\n\n{x.raw_command}\n\n{x.raw_output}')

        tests_by_task[task_id] = {
            'agent': cmd_run_actions,
            'agent_made': agent_files_by_task[task_id]
        }

    display_test_selection_stats_split(tests_by_task, report_path, task_ids, skip_ids)
    return tests_by_task

def analyze_test_selection_agentless(traj_path: str, report_path: str, task_ids: list[str]=[], skip_ids: list[str]=[]):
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

    display_agentless_regression_stats(agent_tests_by_task, report_path, task_ids, skip_ids)
    return agent_tests_by_task

def display_agentless_regression_stats(tests_by_task: dict, report_path: str, task_ids: list[str], skip_ids: list[str]):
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
        gold_tests, gold_test_directives = gold_by_task[task_id]['files'], gold_by_task[task_id]['directives']

        if task_id.startswith('django'):
            overlap_tests = [x for x in agent_regression_tests if any(d in x for d in gold_test_directives)]
        elif task_id.startswith('sympy'):
            overlap_tests = [x for x in agent_regression_tests if x in gold_test_directives]
        else:
            overlap_tests = [x for x in agent_regression_tests if x in gold_tests]

        for tracker in task_to_trackers[task_id]:
            if len(agent_regression_tests) >= 1:
                tracker['agent_attempt'] += 1
                if task_id in resolved_ids:
                    tracker['agent_resolved'] += 1

            if len(overlap_tests) >= 1:
                tracker['overlap_attempt'] += 1
                if task_id in resolved_ids:
                    tracker['overlap_resolved'] += 1

    print('\nREGRESSION TEST STATS\nall,singlefile,multifile,easy,moderate,hard,veryhard,resolved,unresolved')
    all_categories = ['META.COUNT', 'agent_attempt', 'agent_resolved', 'overlap_attempt', 'overlap_resolved']
    for key in all_categories:
        row_str = str(totals[key])
        for t in [singlefile, multifile, easy, moderate, hard, veryhard, resolved, unresolved]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')

def display_test_selection_stats_split(tests_by_task: dict, report_path: str, task_ids: list[str], skip_ids: list[str]):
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

    for task_id, test_dict in tests_by_task.items():
        _agent_run_tests, agent_made_files = test_dict['agent'], test_dict['agent_made']
        gold_tests, gold_test_directives = gold_by_task[task_id]['files'], gold_by_task[task_id]['directives']

        agent_regression_tests, agent_repro_tests = [], []
        for agent_cmd in _agent_run_tests:
            for (cmd, path, cmd_type) in agent_cmd.parsed_commands:
                # filter for only regression tests
                if path not in agent_made_files:
                    agent_cmd_copy = copy.copy(agent_cmd)
                    agent_cmd_copy.parsed_commands = [(cmd, path, cmd_type)]
                    agent_regression_tests.append(agent_cmd_copy)
                else:
                    agent_cmd_copy = copy.copy(agent_cmd)
                    agent_cmd_copy.parsed_commands = [(cmd, path, cmd_type)]
                    agent_repro_tests.append(agent_cmd_copy)

        # agent_repro_success = [x for x in agent_repro_tests if x.exit_code == 0]
        agent_success = [x for x in agent_regression_tests if x.exit_code == 0]
        if task_id.startswith('django'):
            overlap_tests = [x for x in agent_regression_tests if any(d in x.parsed_commands[0][0] for d in gold_test_directives)]
        elif task_id.startswith('sympy'):
            overlap_tests = [x for x in agent_regression_tests if x.parsed_commands[0][1] in gold_test_directives]
        else:
            overlap_tests = [x for x in agent_regression_tests if x.parsed_commands[0][1] in gold_tests]
        overlap_success = [x for x in overlap_tests if x.exit_code == 0]

        for tracker in task_to_trackers[task_id]:
            if len(agent_regression_tests) >= 1:
                tracker['agent_attempt'] += 1
                if task_id in resolved_ids:
                    tracker['agent_attempt_resolved'] += 1
            if len(agent_success) >= 1:
                tracker['agent_success'] += 1
                if task_id in resolved_ids:
                    tracker['agent_success_resolved'] += 1

            if len(overlap_tests) >= 1:
                tracker['overlap_attempt'] += 1
                if task_id in resolved_ids:
                    tracker['overlap_attempt_resolved'] += 1
            if len(overlap_success) >= 1:
                tracker['overlap_success'] += 1
                if task_id in resolved_ids:
                    tracker['overlap_success_resolved'] += 1

        for tracker in task_to_trackers_rep[task_id]:
            if len(agent_repro_tests) >= 1:
                tracker['agent_attempt'] += 1
                if task_id in resolved_ids:
                    tracker['agent_resolved'] += 1
            # if len(agent_repro_success) >= 1:
            #     tracker['agent_success'] += 1

    print('\nREGRESSION TEST STATS\nall,singlefile,multifile,easy,moderate,hard,veryhard,resolved,unresolved')
    all_categories = ['META.COUNT', 'agent_attempt', 'agent_success', 'agent_attempt_resolved', 'agent_success_resolved', 'overlap_attempt', 'overlap_success',  'overlap_attempt_resolved', 'overlap_success_resolved']
    for key in all_categories:
        row_str = str(totals[key])
        for t in [singlefile, multifile, easy, moderate, hard, veryhard, resolved, unresolved]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')

    print('\nREPRODUCER TEST STATS\nall,singlefile,multifile,easy,moderate,hard,veryhard,resolved,unresolved')
    all_categories = ['META.COUNT', 'agent_attempt', 'agent_resolved']
    for key in all_categories:
        row_str = str(totals_rep[key])
        for t in [singlefile_rep, multifile_rep, easy_rep, moderate_rep, hard_rep, veryhard_rep, resolved_rep, unresolved_rep]:
            row_str = f"{row_str},{t[key]}"
        print(f'{row_str},{key}')

def _agentless_reproducer_resolved(run_output: str, task_id: str):
    """Return bool indicating if `run_output` indicates Agentless reproducer test was resolved"""
    run_cmd = '\n+ python3 reproduce_bug.py\n'
    if '\nIssue reproduced' in run_output or '\nOther issues' in run_output:
        return False
    if '\n+ python3 reproduce_bug.py\nIssue resolved' in run_output:
        return True
    if 'Issue resolved' in run_output.split(run_cmd)[-1]:
        return True
    return False

def get_agentless_overfitting(traj_path: str=AGENTLESS_TRAJ, report_path: str=AGENTLESS_RES, task_ids: list[str]=[], skip_ids: list[str]=[]):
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

    for task_id in unresolved_ids:
        task_f = os.path.join(traj_path, f'{task_id}.traj')
        if not os.path.isfile(task_f):
            raise FileNotFoundError(f'{func_name}: Agentless trajectory file not found for task {task_id}:\n\t{task_f}')

        # get agent trajectory
        with open(task_f, 'r') as f:
            agent_traj = json.load(f)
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

    print('\nAGENTLESS OVERFIT REPRODUCER STATS\nPercentage of tasks overfit (by task difficulty category):')
    print(f"All tasks: {round(totals['overfit']/totals['META.COUNT'] *100, 2)}% ({totals['overfit']}/{totals['META.COUNT']})")
    print(f"Easy tasks: {round(easy['overfit']/easy['META.COUNT']*100, 2)}% ({easy['overfit']}/{easy['META.COUNT']})")
    print(f"Moderate tasks: {round(moderate['overfit']/moderate['META.COUNT']*100, 2)}% ({moderate['overfit']}/{moderate['META.COUNT']})")
    print(f"Hard tasks: {round(hard['overfit']/hard['META.COUNT']*100, 2)}% ({hard['overfit']}/{hard['META.COUNT']})")

def agentless_reproducer_success(traj_path: str=AGENTLESS_TRAJ, report_path: str=AGENTLESS_RES, task_ids: list[str]=[], skip_ids: list[str]=[]):
    """Run analysis of how often Agentless triggers bug with reproducer and get correlation to success."""

    if not task_ids:
        task_ids = all_swe_verified_ids()
    if skip_ids:
        task_ids = [x for x in task_ids if x not in skip_ids]

    report = get_report(report_path, skip_ids=skip_ids)
    tasks_by_cat = tasks_by_difficulty(skip_ids=skip_ids)
    all_res = []

    # used to manually validate weaker conditions for reproducer triggered
    def _agentless_reproducer_triggered(run_output: str, task_id: str):
        run_cmd = '\n+ python3 reproduce_bug.py\n'
        if '\nIssue resolved' in run_output or '\nOther issues' in run_output:
            return ('false', '')
        if 'python3 reproduce_bug.py\nIssue reproduced' in run_output:
            return ('true', '')
        if run_output.endswith('\nIssue reproduced\n') and run_cmd in run_output:
            return ('check1', run_output.split(run_cmd)[-1])
        if run_cmd in run_output and '\nIssue reproduced' in run_output:
            if '\nIssue reproduced' in run_output.split(run_cmd)[-1]:
                return ('check2', run_output.split(run_cmd)[-1])
        return ('false', '')

    # used to manually validate weaker conditions for reproducer resolution
    def _agentless_reproducer_resolved_strict(run_output: str, task_id: str):
        if 'python3 reproduce_bug.py\nIssue resolved' in run_output:
            return 'true'
        return 'false'

    for task in task_ids:
        task_f = os.path.join(traj_path, f'{task}.traj')
        if not os.path.isfile(task_f):
            raise FileNotFoundError(f'{func_name}: Agentless trajectory file not found for task {task}:\n\t{task_f}')

        # get agent trajectory
        with open(task_f, 'r') as f:
            agent_traj = json.load(f)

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

    display_agentless_reproducer(all_res)

    return all_res

def display_agentless_reproducer(results: dict):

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

    print(f'\nAGENTLESS REPRODUCER STATS')
    print(f'task difficulty,R generated,R triggered,R resolved,R overfit,generated+resolved,generated+unresolved')
    for category, num_list in calc_out.items():
        out_str = f'{category}'
        for stat in num_list[:-1]:
            out_str = f'{out_str},{round(stat / num_list[-1] * 100, 1)}'
        # out_str = f'{out_str},{round(num_list[2] / num_list[1] * 100, 1)}'
        print(out_str)

def display_performance_by_cat(report_path: str, skip_ids: list[str]=[]):

    tasks_by_cat = tasks_by_difficulty(skip_ids=skip_ids)
    report = get_report(report_path, skip_ids=skip_ids)
    resolved_ids = report['resolved_ids']

    row_label, row_total, row_res = '', '', ''

    for key, val in tasks_by_cat.items():
        total = len([x for x in val if x not in skip_ids])
        resolved = len([x for x in val if x not in skip_ids and x in resolved_ids])
        if row_label:
            row_label = f'{row_label},{key}'
            row_total = f'{row_total},{total}'
            row_res = f'{row_res},{resolved}'
        else:
            row_label = f'{key}'
            row_total = f'{total}'
            row_res = f'{resolved}'

    print(f'{row_label}\n{row_total}\n{row_res}')

def display_traj_openhands(task_id: str):

    files = os.listdir(os.path.join(OPENHANDS_TRAJ, task_id))
    assert len(files) == 1, f'Multiple trajectory paths found for task id {task_id}, expected only one:'

    trajectory_file = os.path.join(OPENHANDS_TRAJ, task_id, files[0])
    with open(trajectory_file, 'r') as f:
        agent_traj = json.load(f)
    fnc_messages = agent_traj['fncall_messages']
    fnc_messages.append(agent_traj['fncall_response']['choices'][0]['message'])

    for msg in fnc_messages:
        if msg['role'] != 'assistant':
            continue
        tool_calls = msg['tool_calls']
        for tool_call in tool_calls:
            tool_id = tool_call['id']
            tool_func = tool_call['function']['name']
            tool_args = json.loads(tool_call['function']['arguments'])
            print(f"\n\nAgent tool call: {tool_id}\nTool:\t\t{tool_func}\nCommand:\t{tool_args.get('command')}")
            if tool_args.get('path'):
                print(f"Path:\t\t{tool_args['path']}")

    results_f = os.path.join(OPENHANDS_TRAJ, '../all_preds.jsonl')
    with open(results_f, 'r') as f:
        all_results_lns = f.readlines()
    all_results = [json.loads(x) for x in all_results_lns]
    for res in all_results:
        if res['instance_id'] != task_id:
            continue
        print(f"\nPatch:\n{res['model_patch']}")
        return None

if __name__ == "__main__":

    # TO RUN:
    #   1. Update global variables (e.g. OPENHANDS_TRAJ, OPENHANDS_RES) to paths of agent trajectories
    #   2. Run `python agent_trajectory_analysis.py`

    # ACTION SPACE EXPLORATION (RQ3)
    # part a: tooling
    display_actions('openhands', OPENHANDS_TRAJ, OPENHANDS_RES)
    display_actions('sweagent', SWE_AGENT_TRAJ, SWE_AGENT_RES)
    display_actions('masai', MASAI_TRAJ, MASAI_RES)
    # part b: bash command usage
    get_all_cmd_multiswe(OPENHANDS_TRAJ, report_path=OPENHANDS_RES, verbose=False)
    display_bash_cmds_sweagent(SWE_AGENT_TRAJ, SWE_AGENT_RES)
    display_bash_cmds_masai(MASAI_TRAJ, MASAI_RES)

    # AGENT PATCH VALIDATION ANALYSIS (RQ2)
    no_regression = [
        'django__django-10097',
        'pylint-dev__pylint-4551',
        'pylint-dev__pylint-4604',
        'pylint-dev__pylint-4661',
        'sphinx-doc__sphinx-8595',
        'sphinx-doc__sphinx-9711'
    ]
    print('\n\nanalyzing test selection for MASAI trajectories')
    analyze_test_selection_masai(MASAI_TRAJ, MASAI_RES)
    print('\n\nanalyzing test selection for SWE-Agent trajectories')
    analyze_test_selection_sweagent(SWE_AGENT_TRAJ, SWE_AGENT_RES)
    print('\n\nanalyzing test selection for OpenHands trajectories')
    analyze_test_selection_openhands(OPENHANDS_TRAJ, OPENHANDS_RES)
    print('\n\nanalyzing test selection for Agentless trajectories')
    analyze_test_selection_agentless(AGENTLESS_TRAJ, AGENTLESS_RES)
    # Agentless analysis (Section 6.1.2)
    get_agentless_overfitting()
    agentless_reproducer_success()
