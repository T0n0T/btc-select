import { createPinia } from 'pinia';
import { createApp } from 'vue';
import { detectWindowRole } from './api/ipc';
import App from './App.vue';
import './styles/main.css';
import { applyInitialDocumentAttrs } from './utils/theme';

applyInitialDocumentAttrs(detectWindowRole() === 'ticker');

const app = createApp(App);
app.use(createPinia());
app.mount('#app');
