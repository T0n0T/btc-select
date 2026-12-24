export interface SidebarBadge {
  text: string;
  tone: string;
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
