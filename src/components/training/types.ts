import type { JobInfo } from '@/types/ipc';
import type { CanonicalJobState } from '@/utils/format';

export interface SidebarBadge {
  text: string;
  tone: string;
}

export interface TrainingJobEntry {
  key: string;
  job: JobInfo;
}

export interface OtherActiveJob {
  key: string;
  job: JobInfo;
  state: CanonicalJobState;
}

export interface TierStatusInfo {
  label: string;
  tone: 'ok' | 'gold' | 'danger' | 'dim';
  reason: string;
}

export interface ModelConfigMeta {
  windows: string;
  czsc: string;
  featureCount: number;
  features: string[];
  paramsText: string;
}
