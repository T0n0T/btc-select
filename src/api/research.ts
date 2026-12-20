import { ipcRequest } from './ipc';
import type {
  ExperimentSubmitParams,
  ResearchCompareResult,
  ResearchEvaluationStarted,
  ResearchGrantCreated,
  ResearchReport,
  ResearchRunPage,
  ResearchStudy,
  ResearchStudyList,
  StudyCreateParams,
} from '@/types/research';
import {
  normalizeCompareResponse,
  normalizeEvaluationStarted,
  normalizeGrantCreated,
  normalizeReportResponse,
  normalizeRunPageResponse,
  normalizeStudy,
  normalizeStudyListResponse,
} from '@/utils/researchNormalize';

async function research(action: string, params: Record<string, unknown> = {}): Promise<unknown> {
  return ipcRequest('research', { action, ...params });
}

function requireStudy(raw: unknown): ResearchStudy {
  const study = normalizeStudy(raw);
  if (!study) throw new Error('研究数据格式无效');
  return study;
}

export async function createStudy(params: StudyCreateParams): Promise<ResearchStudy> {
  const payload: Record<string, unknown> = {
    symbol: params.symbol,
    strategy: params.strategy,
    allowed_strategies: params.allowed_strategies,
    tier: params.tier,
    budget: params.budget,
  };
  if (params.config) payload.config = params.config;
  return requireStudy(await research('study.create', payload));
}

export async function listStudies(): Promise<ResearchStudyList> {
  return normalizeStudyListResponse(await research('study.list'));
}

export async function getStudy(studyId: string): Promise<ResearchStudy> {
  return requireStudy(await research('study.get', { study_id: studyId }));
}

export async function createGrant(
  studyId: string,
  expiresHours: number,
): Promise<ResearchGrantCreated> {
  return normalizeGrantCreated(
    await research('grant.create', { study_id: studyId, expires_hours: expiresHours }),
  );
}

export async function revokeGrant(studyId: string, grantId: string): Promise<void> {
  await research('grant.revoke', { study_id: studyId, grant_id: grantId });
}

export async function listExperiments(
  studyId: string,
  offset: number,
  limit: number,
): Promise<ResearchRunPage> {
  return normalizeRunPageResponse(
    await research('experiment.list', { study_id: studyId, offset, limit }),
  );
}

export async function getExperimentReport(
  studyId: string,
  runId: string,
  offset: number,
  limit: number,
): Promise<ResearchReport | null> {
  return normalizeReportResponse(
    await research('experiment.report', {
      study_id: studyId,
      run_id: runId,
      offset,
      limit,
    }),
  );
}

async function runCommand(
  action: 'experiment.pause' | 'experiment.resume' | 'experiment.cancel',
  studyId: string,
  runId: string,
): Promise<void> {
  await research(action, { study_id: studyId, run_id: runId });
}

export async function pauseExperiment(studyId: string, runId: string): Promise<void> {
  await runCommand('experiment.pause', studyId, runId);
}

export async function resumeExperiment(studyId: string, runId: string): Promise<void> {
  await runCommand('experiment.resume', studyId, runId);
}

export async function cancelExperiment(studyId: string, runId: string): Promise<void> {
  await runCommand('experiment.cancel', studyId, runId);
}

export async function compareExperiments(
  studyId: string,
  baselineId: string,
  candidateId: string,
): Promise<ResearchCompareResult> {
  return normalizeCompareResponse(
    await research('experiment.compare', {
      study_id: studyId,
      baseline_id: baselineId,
      candidate_id: candidateId,
    }),
  );
}

export async function startEvaluation(
  studyId: string,
  runId: string,
  requestId: string,
): Promise<ResearchEvaluationStarted> {
  return normalizeEvaluationStarted(
    await research('evaluation.start', {
      study_id: studyId,
      run_id: runId,
      request_id: requestId,
    }),
  );
}

export async function submitExperiment(params: ExperimentSubmitParams): Promise<unknown> {
  return research('experiment.submit', {
    study_id: params.study_id,
    config: params.config,
    request_id: params.request_id,
    hypothesis: params.hypothesis,
  });
}

export async function resumeEvaluation(studyId: string, runId: string, evaluationId: string, requestId: string): Promise<void> {
  await research('evaluation.resume', { study_id: studyId, run_id: runId,
    evaluation_id: evaluationId, request_id: requestId });
}

export async function changeStudy(studyId: string, action: 'pause' | 'resume' | 'close' | 'cleanup'): Promise<ResearchStudy> {
  return requireStudy(await research('study.' + action, { study_id: studyId }));
}

export async function updateBudget(studyId: string, budget: Record<string, number>): Promise<ResearchStudy> {
  return requireStudy(await research('study.update_budget', { study_id: studyId, budget }));
}
