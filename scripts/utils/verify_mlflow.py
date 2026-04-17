import mlflow
from mlflow.tracking import MlflowClient
import sys

mlflow.set_tracking_uri('http://127.0.0.1:5000')
client = MlflowClient()
experiment_name = 'TCC_DryRun_Refactored'

print(f'Checking experiment: {experiment_name}')
exp = client.get_experiment_by_name(experiment_name)
if not exp:
    print('Error: Experiment not found!')
    sys.exit(1)

runs = client.search_runs(experiment_ids=[exp.experiment_id], order_by=['attribute.start_time DESC'], max_results=5)

parent_run = None
for r in runs:
    if 'run_name_tag' in r.data.tags:
        parent_run = r
        break

if not parent_run:
    print('Error: Parent run not found!')
    sys.exit(1)

print(f'Parent Run: {parent_run.info.run_id}')

print('\n--- Artifacts (Root) ---')
artifacts = client.list_artifacts(parent_run.info.run_id)
model_found_in_root = False
for art in artifacts:
    print(f'- {art.path} (is_dir={art.is_dir})')
    if art.path == 'model':
        model_found_in_root = True

if model_found_in_root:
    print('✅ "model" artifact directory found in root!')
    print('\n--- Artifacts (model/) ---')
    try:
        model_artifacts = client.list_artifacts(parent_run.info.run_id, path='model')
        for art in model_artifacts:
            print(f'- {art.path}')
    except Exception as e:
        print(f'Error listing model artifacts: {e}')
else:
    print('❌ "model" artifact directory NOT found in root.')

print('\n--- Model Registry ---')
run_name_tag = parent_run.data.tags.get('run_name_tag')
if run_name_tag:
    print(f'Checking registered model: {run_name_tag}')
    try:
        versions = client.search_model_versions(f"name='{run_name_tag}'")
        if versions:
            print(f'✅ Found {len(versions)} versions for model {run_name_tag}.')
            for v in versions:
                print(f'  - Version: {v.version}, Run ID: {v.run_id}, Status: {v.status}')
        else:
            print(f'⚠️ No versions found for model {run_name_tag}.')
    except Exception as e:
        print(f'Error searching model versions: {e}')

print('\n--- Child Runs ---')
child_runs = client.search_runs(experiment_ids=[exp.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{parent_run.info.run_id}'")
if child_runs:
    print(f'✅ Found {len(child_runs)} child runs.')
else:
    print('⚠️ No child runs found.')
