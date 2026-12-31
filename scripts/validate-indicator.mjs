import { readFile } from 'node:fs/promises';
import process from 'node:process';
import { parseImportedIndicatorText } from '../src/utils/importedIndicators.ts';

const filePath = process.argv[2];
if (!filePath) {
  console.error('用法: node --experimental-strip-types scripts/validate-indicator.mjs <indicator.json>');
  process.exit(2);
}

try {
  const text = await readFile(filePath, 'utf8');
  const parsed = parseImportedIndicatorText(text);
  const { definition } = parsed;
  console.log(`OK: ${parsed.title}`);
  console.log(`id: ${parsed.id}`);
  console.log(`pane: ${definition.metadata.overlay ? '主图叠加' : '独立副图'}`);
  console.log(`语义色: ${parsed.usesSemanticColors ? '支持（up / down 跟随涨跌配色）' : '无（固定颜色）'}`);
  console.log(`inputs: ${definition.inputConfig.map((input) => input.id).join(', ') || '(none)'}`);
  console.log(`plots: ${definition.plotConfig.map((plot) => plot.id).join(', ') || '(none)'}`);
  console.log('状态: 可导入，公式已用 320 根合成 K 线试算');
} catch (error) {
  console.error(`INVALID: ${error instanceof Error ? error.message : String(error)}`);
  process.exit(1);
}
