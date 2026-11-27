-- 기존 스키마(FTS 색인 도입 전) DB를 만드는 합성 fixture. 실제 문서·고객 데이터 아님.
-- synthetic: tests/fixtures/synthetic_ko_8.txt (sha256 fa6bb07a...), demo: examples/demo.txt (sha256 6f785265...)
CREATE TABLE evidence (doc_id TEXT, version TEXT, line INTEGER, excerpt TEXT, PRIMARY KEY(doc_id, line));
INSERT INTO evidence VALUES ('demo', '6f785265bb9d274b3fe8ec6659de3cc1c1f31d18d4d98e4f51074022932530a3', 1, 'consili 시연용 가상 문서 운영 지침');
INSERT INTO evidence VALUES ('demo', '6f785265bb9d274b3fe8ec6659de3cc1c1f31d18d4d98e4f51074022932530a3', 2, '문서 담당자는 개정본을 등록할 때 변경 사유를 기록한다.');
INSERT INTO evidence VALUES ('synthetic', 'fa6bb07ab998402d0dc19b6cee1f93547ec354803a1d3ca14f3e94f9d187ef20', 1, '제1조 이 지침은 문서 개정 절차를 정한다.');
INSERT INTO evidence VALUES ('synthetic', 'fa6bb07ab998402d0dc19b6cee1f93547ec354803a1d3ca14f3e94f9d187ef20', 2, '제2조 문서 담당자는 개정본을 등록할 때 변경 사유를 기록한다.');
INSERT INTO evidence VALUES ('synthetic', 'fa6bb07ab998402d0dc19b6cee1f93547ec354803a1d3ca14f3e94f9d187ef20', 3, '제3조 개정 사유가 없으면 등록을 거부한다.');
INSERT INTO evidence VALUES ('synthetic', 'fa6bb07ab998402d0dc19b6cee1f93547ec354803a1d3ca14f3e94f9d187ef20', 4, '제4조 담당자가 부재하면 대리인이 승인한다.');
INSERT INTO evidence VALUES ('synthetic', 'fa6bb07ab998402d0dc19b6cee1f93547ec354803a1d3ca14f3e94f9d187ef20', 5, '개정본 등록 시 변경사유 기재가 필요한가요?');
INSERT INTO evidence VALUES ('synthetic', 'fa6bb07ab998402d0dc19b6cee1f93547ec354803a1d3ca14f3e94f9d187ef20', 6, '문서를 폐기하려면 보존 기한을 확인한다.');
INSERT INTO evidence VALUES ('synthetic', 'fa6bb07ab998402d0dc19b6cee1f93547ec354803a1d3ca14f3e94f9d187ef20', 7, '승인권자는 개정 내용을 검토한다.');
INSERT INTO evidence VALUES ('synthetic', 'fa6bb07ab998402d0dc19b6cee1f93547ec354803a1d3ca14f3e94f9d187ef20', 8, '제13조 보존 기한이 지난 문서는 폐기한다.');
