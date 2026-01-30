import json
from unidiff import PatchSet
from collections import defaultdict
from datasets import load_dataset
from unidiff.errors import UnidiffParseError

AGENT_MODEL_FILE_PATH = '<PATH>/raw_patch_data_agent_vs_developer_with_preds.json' # point to the predictions json file

DIFFICULTY_LEVELS = {"<15 min fix": "easy", "15 min - 1 hour": "moderate", "1-4 hours": "hard", ">4 hours": "very hard"}
PATCH_SOURCES = ["agent_patch", "ground_truth_patch"]
PATCH_CATEGORIES = ['overall', 'easy', 'moderate', 'hard', 'very hard', 'resolved']

EMPTY_PATCH_INSTANCES = ['django__django-11276', 'django__django-11333', 'django__django-11728', 'django__django-12273', 
                            'django__django-13315', 'django__django-14351', 'django__django-14434', 'pydata__xarray-4966', 
                            'pydata__xarray-6721', 'sphinx-doc__sphinx-11445', 'sphinx-doc__sphinx-8265', 'sphinx-doc__sphinx-9673', 
                            'sympy__sympy-13031', 'astropy__astropy-13579', 'django__django-13837', 'sympy__sympy-18199', 
                            'django__django-11555', 'django__django-16116', 'pytest-dev__pytest-7982', 'scikit-learn__scikit-learn-13439', 'sphinx-doc__sphinx-10435', 
                            'sphinx-doc__sphinx-10449', 'sphinx-doc__sphinx-7454', 'sphinx-doc__sphinx-7910']
TOO_MANY_FILE_EDITS_INSTANCES = ['psf__requests-1142', 'sphinx-doc__sphinx-9229', 'sphinx-doc__sphinx-10323', 
                                    'sphinx-doc__sphinx-8459', 'sphinx-doc__sphinx-8638', 'sphinx-doc__sphinx-7757', 
                                    'django__django-13925', 'sphinx-doc__sphinx-9602', 'django__django-13807', 
                                    'sphinx-doc__sphinx-7590', 'sphinx-doc__sphinx-9281', 'sphinx-doc__sphinx-8548', 
                                    'sphinx-doc__sphinx-8551']
SHORT_HUNK_INSTANCES = ['sympy__sympy-22714', 'sympy__sympy-15599', 'sphinx-doc__sphinx-7748', 
                        'django__django-16631', 'sympy__sympy-13757', 'sphinx-doc__sphinx-9658', 
                        'django__django-13794', 'scikit-learn__scikit-learn-13124', 'scikit-learn__scikit-learn-25931', 
                        'sympy__sympy-18189', 'django__django-15563', 'sphinx-doc__sphinx-9258', 
                        'sphinx-doc__sphinx-8721', 'django__django-13741', 'sympy__sympy-23534', 
                        'astropy__astropy-12907', 'astropy__astropy-13977', 'pydata__xarray-6599', 
                        'django__django-11292', 'sympy__sympy-18698', 'sympy__sympy-12096', 
                        'sympy__sympy-14976', 'django__django-11133', 'pytest-dev__pytest-10356', 
                        'django__django-15104', 'sphinx-doc__sphinx-8056', 'django__django-12193', 
                        'astropy__astropy-7606', 'astropy__astropy-14309', 'pylint-dev__pylint-8898', 
                        'astropy__astropy-13236', 'sympy__sympy-22080', 'psf__requests-1766', 
                        'sympy__sympy-16450', 'scikit-learn__scikit-learn-14053', 'sympy__sympy-19346', 
                        'django__django-14725', 'scikit-learn__scikit-learn-13135', 'sympy__sympy-15809', 
                        'sphinx-doc__sphinx-9229', 'sphinx-doc__sphinx-9602', 'sphinx-doc__sphinx-10323', 
                        'sphinx-doc__sphinx-8459', 'psf__requests-1142']

def load_json_to_dict(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data


def get_diff_patches_file_count(patches):
    edit_details = set()
    for p in patches:
        file_name = p.path
        edit_details.add(file_name)
    return len(edit_details)

def get_hunks_count(diff):
    diff_size = len(diff.split("\n"))
    hunk_count = 0
    files_set = set()
    hunk_sizes = []
    avg_hunk_size = 0
    new_files_count = 0
    reproduce_files_count = 0
    try:
        patchset = PatchSet.from_string(diff)
    except UnidiffParseError as e:
        print(diff)
        print(f"Error parsing diff: {e}")
        return hunk_count, len(files_set), diff_size, avg_hunk_size, new_files_count, reproduce_files_count
    for patched_file in patchset:
        if patched_file.is_added_file:
            new_files_count += 1
            if patched_file.path.endswith("reproduce_issue.py"):
                reproduce_files_count += 1
        files_set.add(patched_file.path)
        hunk_count += len(patched_file)
        for hunk in patched_file:
            hunk_sizes.append(len(hunk))
    if hunk_count != 0:
        avg_hunk_size = sum(hunk_sizes) / hunk_count
    files_count = len(files_set)

    return hunk_count, files_count, diff_size, avg_hunk_size, new_files_count, reproduce_files_count


def get_instance_difficulty(swe_verified):
    instance_difficulty = dict()
    for sample in swe_verified:
        instance_difficulty[sample['instance_id']] = DIFFICULTY_LEVELS[sample['difficulty']]
    return instance_difficulty


def main():
    swe_verified = load_dataset("princeton-nlp/SWE-bench_Verified", split='test')
    instance_difficulty = get_instance_difficulty(swe_verified)

    data = load_json_to_dict(AGENT_MODEL_FILE_PATH)

    agent_model_stats = {}

    empty_patches = defaultdict(int)
    many_file_patches = defaultdict(int)
    hunk_error_patches = defaultdict(int)

    too_many_files_in_edit = set()
    short_hunk_error = set()
    total_samples = 0
    for difficulty, instances in data.items():
        for instance_id, agent_samples in instances.items():
            for agent_model, diffs in agent_samples.items():
                if agent_model not in ['20241028_agentless-1.5_gpt4o', '20250122_autocoderover-v2.1-claude-3-5-sonnet-20241022', '20240612_MASAI_gpt4o']:
                    if agent_model not in agent_model_stats:
                        gen_patch_stats = defaultdict(dict)
                        agent_model_stats[agent_model] = gen_patch_stats
                    total_samples += 1

                    for generator in PATCH_SOURCES:
                        
                        if  instance_id not in EMPTY_PATCH_INSTANCES \
                        and instance_id not in SHORT_HUNK_INSTANCES \
                        and instance_id not in TOO_MANY_FILE_EDITS_INSTANCES:
                            
                            if not diffs[generator]:
                                print(f"Empty patch for {agent_model}, {instance_id}")
                                empty_patches[agent_model] += 1
                            hunks_count, files_count, diff_size, avg_hunks_size, new_files_count, reproduce_files_count  = get_hunks_count(diffs[generator])
                            
                            if diff_size > 0 and hunks_count == 0 and files_count == 0:
                                short_hunk_error.add(instance_id)
                                hunk_error_patches[agent_model] += 1
                                print(f"{agent_model}, {instance_id}")
                            
                            if files_count > 21 and not diffs['resolved']:
                                if generator == "ground_truth_patch": #sympy__sympy-13091
                                    print(f"Increase `files_count`, {files_count}, for {agent_model}, {instance_id}, {files_count}")
                                print(f"Many file changes for {agent_model}, {instance_id}, {files_count}")
                                too_many_files_in_edit.add(instance_id)
                                many_file_patches[agent_model] += 1

                            for pat_cat in PATCH_CATEGORIES:
                                if (pat_cat == 'overall') or \
                                (pat_cat == instance_difficulty[instance_id]) or \
                                (pat_cat == 'resolved' and diffs['resolved']):  
                                    if pat_cat not in agent_model_stats[agent_model][generator]:
                                        agent_model_stats[agent_model][generator][pat_cat] = defaultdict(list)
                                    agent_model_stats[agent_model][generator][pat_cat]["hunks_count"].append(hunks_count)
                                    agent_model_stats[agent_model][generator][pat_cat]["files_count"].append(files_count)
                                    agent_model_stats[agent_model][generator][pat_cat]["diff_sizes"].append(diff_size)
                                    agent_model_stats[agent_model][generator][pat_cat]["avg_hunks_sizes"].append(avg_hunks_size)
                                    agent_model_stats[agent_model][generator][pat_cat]["new_files_counts"].append(new_files_count)
                                    agent_model_stats[agent_model][generator][pat_cat]["reproduce_files_count"].append(reproduce_files_count)



    print(empty_patches)
    print(many_file_patches)
    print(too_many_files_in_edit)
    print("-------------------------")
    print(hunk_error_patches)
    print(short_hunk_error)
    for agent_model, gen_stats in agent_model_stats.items():
        print(f"------------------{agent_model}---------------------")
        for generator, stats in gen_stats.items():
            print(f"-----For {generator}-----")
            for diffifulty_level in ["overall", 'easy', 'moderate', 'hard', 'very hard', 'resolved']:
                print(f"--{diffifulty_level}\t{len(stats[diffifulty_level]['diff_sizes'])}--")
                print(f"diff size: {sum(stats[diffifulty_level]['diff_sizes'])/len(stats[diffifulty_level]['diff_sizes'])}")
                print(f"Avg files in diff: {sum(stats[diffifulty_level]['files_count'])/len(stats[diffifulty_level]['files_count'])}")
                print(f"Avg number of chunks in diff: {sum(stats[diffifulty_level]['hunks_count'])/len(stats[diffifulty_level]['hunks_count'])}")
                print(f"Avg hunk size: {sum(stats[diffifulty_level]['avg_hunks_sizes'])/len(stats[diffifulty_level]['avg_hunks_sizes'])}")
                print(f"Avg new files count: {sum(stats[diffifulty_level]['new_files_counts'])/len(stats[diffifulty_level]['new_files_counts'])}")
                print(f"Avg reproduce files count: {sum(stats[diffifulty_level]['reproduce_files_count'])/len(stats[diffifulty_level]['reproduce_files_count'])}")
            print("\n\n")
        print(f"-----------------------------------------------")
    
    
    

if __name__ == "__main__":
    main()